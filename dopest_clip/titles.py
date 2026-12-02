"""Animated, timed text overlays (trailer titles, subtitles, slam text) as an ASS script.

`build_titles_ass(overlays, width, height)` turns a list of overlay dicts into a complete
ASS script that libass burns in through ffmpeg's `subtitles=` filter, so the text goes on
in the SAME x264 encode as the rest of the picture (render_montage(overlays=...) or
burn_text). Every animation is plain ASS override tags (\\fad, \\t, \\move, \\fscx...), and
every glowing overlay is two events: a blurred accent-coloured glow layer under a crisp one
(the boxed subtitle style is a single event). Text that would leave the 5% safe area is
shrunk to fit; [x, y] positions are clamped inside it.

Overlay fields (times are seconds on the OUTPUT timeline):
  text   required; "\\n" = line break. ASS specials ({, }, \\) are escaped, never tags.
  start, end   required, 0 <= start < end.
  style  title | headline | flash | subtitle | kicker | story    (default title)
  anim   fade | pop | slam | slide | typewriter | glow-pulse    (default: the style's)
  pos    center | upper | lower | top-left | top-right | bottom-left | bottom-right,
         or [x, y] fractions of the frame (the text's centre)   (default: the style's)
  size   font em size as a fraction of the video height, like a design tool's font size
         (overrides the style's: title .13, headline .085, flash .10, subtitle .045,
         kicker .035, story .048)
  color  "#RRGGBB" text colour; accent  "#RRGGBB" glow colour (flash: final fill;
         story: the soft shadow, default black)
  font   font family name (default Anton, story Inter; both bundled in config.FONTS_DIR)
  fade_in, fade_out   seconds; override the anim's own in/out fade (story: 0.7 / 0.7)

The story style is calm narrative reading text: sentence case Inter, white over a soft dark
shadow, word-wrapped to 70% of the frame width in balanced lines (at most 4; longer text
is shrunk until it fits).
"""

import re
import struct
from functools import lru_cache
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from . import config, media
from .captions import _ass_time

FONTS_DIR = config.FONTS_DIR
DEFAULT_FONT = "Anton"
# family -> bundled file; text in these fonts is measured with the real metrics
FONT_FILES = {"anton": "Anton-Regular.ttf", "inter": "Inter-Regular.ttf"}
DEFAULT_ACCENT = "#36C8FF"
SAFE = 0.05          # safe-area margin, fraction of each frame dimension
OUT_MS = 200         # every overlay fades (and, for the hard anims, scales) out over this

# size: fraction of video height. outline / glow_bord / glow_blur / spacing: fraction of the
# font size. glow_alpha: ASS alpha of the glow layer (00 opaque .. FF invisible).
STYLES = {
    "title": {"size": 0.13, "color": "#FFFFFF", "outline": 0.035, "outline_color": "#06080F",
              "glow": True, "glow_bord": 0.09, "glow_blur": 0.12, "glow_alpha": 0x18,
              "spacing": 0.01, "anim": "slam", "pos": "center"},
    "headline": {"size": 0.085, "color": "#FFFFFF", "outline": 0.03, "outline_color": "#06080F",
                 "glow": True, "glow_bord": 0.08, "glow_blur": 0.12, "glow_alpha": 0x20,
                 "spacing": 0.01, "anim": "pop", "pos": "center"},
    "flash": {"size": 0.10, "color": None, "outline": 0.035, "outline_color": "#06080F",
              "glow": True, "glow_bord": 0.09, "glow_blur": 0.13, "glow_alpha": 0x10,
              "spacing": 0.01, "anim": "slam", "pos": "center"},
    "subtitle": {"size": 0.045, "color": "#FFFFFF", "outline": 0.26, "outline_color": "#000000",
                 "box": True, "box_alpha": 0x70, "glow": False,
                 "spacing": 0.02, "anim": "fade", "pos": "lower"},
    "kicker": {"size": 0.035, "color": "#FFFFFF", "outline": 0.05, "outline_color": "#06080F",
               "glow": True, "glow_bord": 0.10, "glow_blur": 0.25, "glow_alpha": 0x80,
               "spacing": 0.22, "upper": True, "anim": "fade", "pos": "upper"},
    # calm reading text: the "glow" layer is a soft dark shadow (accent default black) set a
    # little below the text; wrapped to `wrap` of the frame width in at most `max_lines`
    "story": {"size": 0.048, "color": "#FFFFFF", "outline": 0.0, "outline_color": "#000000",
              "glow": True, "glow_bord": 0.08, "glow_blur": 0.30, "glow_alpha": 0x38,
              "shadow_dy": 0.05, "accent": "#000000", "font": "Inter",
              "spacing": 0.0, "anim": "fade", "pos": "center", "wrap": 0.70, "max_lines": 4,
              "fade_in": 0.7, "fade_out": 0.7},
}
ANIMS = ("fade", "pop", "slam", "slide", "typewriter", "glow-pulse")
# name -> (\an alignment, x, y) with x, y as frame fractions
POSITIONS = {
    "center": (5, 0.5, 0.5),
    "upper": (8, 0.5, 0.10),
    "lower": (2, 0.5, 0.90),
    "top-left": (7, SAFE, SAFE),
    "top-right": (9, 1 - SAFE, SAFE),
    "bottom-left": (1, SAFE, 1 - SAFE),
    "bottom-right": (3, 1 - SAFE, 1 - SAFE),
}
FIELDS = {"text", "start", "end", "style", "anim", "pos", "size", "color", "accent", "font",
          "fade_in", "fade_out"}

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_WJ = "⁠"  # word joiner: breaks a user "\N" / "\h" without showing anything


def _ass_color(hex_rgb: str) -> str:
    """'#RRGGBB' -> ASS '&HBBGGRR&' (alpha set separately with \\1a/\\3a)."""
    r, g, b = hex_rgb[1:3], hex_rgb[3:5], hex_rgb[5:7]
    return f"&H{b}{g}{r}&".upper()


def _alpha(a: int) -> str:
    return f"&H{max(0, min(255, int(a))):02X}&"


def _escape_char(ch: str) -> str:
    if ch == "\\":
        return "\\" + _WJ
    if ch in "{}":
        return "\\" + ch
    return ch


def escape_text(text: str) -> str:
    """User text -> ASS event text: braces/backslashes are literal, '\\n' is a line break."""
    return "".join("\\N" if ch == "\n" else _escape_char(ch)
                   for ch in text.replace("\r\n", "\n").replace("\r", "\n"))


# --- font metrics (to keep long text inside the safe area) ---------------------------

@lru_cache(maxsize=None)
def _font_metrics(path: str):
    """(em_per_fontsize, PIL font at 1000 px/em) for a TTF. libass sizes a font like VSFilter:
    font size = winAscent + winDescent, so em = size * unitsPerEm / (winAscent + winDescent)."""
    from PIL import ImageFont
    data = Path(path).read_bytes()
    tables = {}
    for i in range(struct.unpack(">H", data[4:6])[0]):
        tag, _, off, _ = struct.unpack(">4sIII", data[12 + 16 * i:28 + 16 * i])
        tables[tag] = off
    upem = struct.unpack(">H", data[tables[b"head"] + 18:tables[b"head"] + 20])[0]
    os2 = tables[b"OS/2"]
    asc, desc = struct.unpack(">HH", data[os2 + 74:os2 + 78])
    return upem / (asc + desc), ImageFont.truetype(path, 1000)


def _metrics(font: str = DEFAULT_FONT):
    """Metrics of the bundled file for `font`; a family that is not bundled is measured as Anton."""
    try:
        return _font_metrics(str(FONTS_DIR / FONT_FILES.get(font.lower(), FONT_FILES["anton"])))
    except (OSError, ImportError, KeyError, struct.error):
        return None


def _em_ratio(font: str = DEFAULT_FONT) -> float:
    m = _metrics(font)
    return m[0] if m else 0.577  # Anton: unitsPerEm / (winAscent + winDescent)


def _text_width(lines: list[str], em: float, spacing_px: float, font: str = DEFAULT_FONT) -> float:
    """Estimated rendered width (script px) of the widest line at an em size of `em` px.
    Uses the bundled font's metrics (Anton's for a family that is not bundled)."""
    m = _metrics(font)
    if not m:
        return max(len(s) * (em * 0.5 + spacing_px) for s in lines)
    return max(m[1].getlength(s) * em / 1000 + spacing_px * len(s) for s in lines)


def _greedy(words: list[str], fits) -> list[str]:
    lines = []
    for w in words:
        if lines and fits(lines[-1] + " " + w):
            lines[-1] += " " + w
        else:
            lines.append(w)
    return lines


def wrap_lines(text: str, max_w: float, em: float, spacing_px: float = 0.0,
               font: str = DEFAULT_FONT) -> list[str]:
    """Word-wrap each paragraph ("\n"-separated) of `text` to `max_w` px in BALANCED lines:
    the fewest lines greedy wrapping needs, at the narrowest width that still gives that
    many, so a paragraph does not end on one lonely word. A word wider than max_w keeps a
    line of its own."""
    out = []

    def width(t):
        return _text_width([t], em, spacing_px, font)

    for para in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        words = para.split()
        if not words:
            out.append("")
            continue
        lines = _greedy(words, lambda t: width(t) <= max_w)
        if len(lines) > 1:
            lo, hi = max(width(w) for w in words), max_w
            for _ in range(20):  # narrowest width with the same line count
                mid = (lo + hi) / 2
                if len(_greedy(words, lambda t: width(t) <= mid)) <= len(lines):
                    hi = mid
                else:
                    lo = mid
            lines = _greedy(words, lambda t: width(t) <= hi)
        out.extend(lines)
    return out


# --- validation ------------------------------------------------------------------------

def _num(o: dict, key: str, i: int) -> float:
    v = o.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v):
        raise ValueError(f"overlay {i}: '{key}' must be a number of seconds, got {v!r}")
    return float(v)


def _color(o: dict, key: str, i: int, default):
    v = o.get(key, default)
    if v is None:
        return None
    if not isinstance(v, str) or not _HEX.match(v):
        raise ValueError(f"overlay {i}: '{key}' must be '#RRGGBB', got {v!r}")
    return v.upper()


def normalize_overlay(o: dict, i: int = 0) -> dict:
    """Validate one overlay dict and fill in its style defaults. Raises ValueError."""
    if not isinstance(o, dict):
        raise ValueError(f"overlay {i}: must be an object, got {type(o).__name__}")
    extra = set(o) - FIELDS
    if extra:
        raise ValueError(f"overlay {i}: unknown field(s) {sorted(extra)} (have: {sorted(FIELDS)})")
    text = o.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"overlay {i}: 'text' must be a non-empty string")
    start, end = _num(o, "start", i), _num(o, "end", i)
    if start < 0 or end <= start:
        raise ValueError(f"overlay {i}: need 0 <= start < end, got start={start} end={end}")
    style = o.get("style", "title")
    if style not in STYLES:
        raise ValueError(f"overlay {i}: unknown style {style!r} (have: {', '.join(STYLES)})")
    st = STYLES[style]
    anim = o.get("anim", st["anim"])
    if anim not in ANIMS:
        raise ValueError(f"overlay {i}: unknown anim {anim!r} (have: {', '.join(ANIMS)})")
    pos = o.get("pos", st["pos"])
    if isinstance(pos, str):
        if pos not in POSITIONS:
            raise ValueError(f"overlay {i}: unknown pos {pos!r} (have: {', '.join(POSITIONS)} or [x, y])")
    elif (isinstance(pos, (list, tuple)) and len(pos) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in pos)):
        pos = [float(pos[0]), float(pos[1])]
    else:
        raise ValueError(f"overlay {i}: pos must be a name or [x, y] fractions in 0..1, got {pos!r}")
    size = o.get("size", st["size"])
    if isinstance(size, bool) or not isinstance(size, (int, float)) or not 0 < size <= 1:
        raise ValueError(f"overlay {i}: size must be a fraction of the video height in (0, 1], got {size!r}")
    font = o.get("font", st.get("font", DEFAULT_FONT))
    if not isinstance(font, str) or not font.strip() or any(c in font for c in ",{}\\\n"):
        raise ValueError(f"overlay {i}: font must be a family name without , {{ }} or \\, got {font!r}")
    accent = _color(o, "accent", i, st.get("accent", DEFAULT_ACCENT))
    color = _color(o, "color", i, st["color"])
    fades = {}
    for key in ("fade_in", "fade_out"):
        if o.get(key) is not None:
            v = _num(o, key, i)
            if v < 0:
                raise ValueError(f"overlay {i}: '{key}' must be >= 0 seconds, got {v:g}")
            fades[key] = v
    if sum(fades.values()) > end - start + 1e-9:
        raise ValueError(f"overlay {i}: fade_in + fade_out ({sum(fades.values()):g} s) exceed "
                         f"its {end - start:g} s on screen")
    return {"text": text, "start": start, "end": end, "style": style, "anim": anim, "pos": pos,
            "size": float(size), "color": color or accent, "accent": accent, "font": font.strip(),
            "fade_in": fades.get("fade_in"), "fade_out": fades.get("fade_out")}


def validate_overlays(overlays, duration: float | None = None) -> list[dict]:
    """Normalize a list of overlays; with `duration`, reject any that end past it."""
    if not isinstance(overlays, (list, tuple)):
        raise ValueError("overlays must be a list of objects")
    out = [normalize_overlay(o, i) for i, o in enumerate(overlays)]
    if duration is not None:
        for i, o in enumerate(out):
            if o["end"] > duration + 1e-6:
                raise ValueError(f"overlay {i} ends at {o['end']:g} s, beyond the {duration:g} s output")
    return out


# --- animation tags ----------------------------------------------------------------------

def _scale(v: float) -> str:
    return f"\\fscx{v:g}\\fscy{v:g}"


def _t(a: float, b: float, tags: str, accel: float | None = None) -> str:
    acc = f",{accel:g}" if accel is not None else ""
    return f"\\t({int(round(a))},{int(round(b))}{acc},{tags})"


def _anim_tags(o: dict, dur: int, glow: bool, st: dict, em: float) -> tuple[str, int]:
    """Override tags animating one layer of an overlay; returns (tags, impact_ms)."""
    anim = o["anim"]
    # compress the in/out timings for very short overlays so they never overlap
    k = min(1.0, dur / 700.0)
    out_ms = OUT_MS * k
    fade_in = None  # None: each anim's own fade-in
    fades = _fade_override(o, st, dur)
    if fades:
        fade_in, out_ms = fades
    tail = dur - out_ms

    def fad(default_in: float) -> str:
        fin = min(default_in, max(0, dur - out_ms)) if fade_in is None else fade_in
        return f"\\fad({int(fin)},{int(out_ms)})"

    tags, hit = "", 0
    if anim == "fade":
        fin = 250 * k if fade_in is None else fade_in
        tags = fad(fin)
        hit = fin
    elif anim == "pop":
        a, b = 170 * k, 280 * k
        tags = (f"{fad(110 * k)}{_scale(60)}"
                + _t(0, a, _scale(108), 0.6) + _t(a, b, _scale(100))
                + _t(tail, dur, _scale(92)))
        hit = a
    elif anim == "slam":
        hit = 120 * k
        overshoot = o["style"] == "flash"
        tags = f"{fad(90 * k)}{_scale(180)}"
        if not glow:
            tags += "\\blur6"  # motion smear while flying in, sharp on impact
            tags += _t(0, hit, f"{_scale(100 if overshoot else 96)}\\blur0", 2.2)
        else:
            tags += _t(0, hit, _scale(100 if overshoot else 96), 2.2)
        if overshoot:  # flash: a quick punch past full size on the beat
            tags += _t(hit, hit + 55 * k, _scale(114)) + _t(hit + 55 * k, hit + 170 * k, _scale(100), 0.7)
        else:          # title: squash settles back to full size
            tags += _t(hit, hit + 90 * k, _scale(100))
        tags += _t(tail, dur, _scale(112), 1.6)
    elif anim == "slide":
        fin = 300 * k
        tags = fad(200 * k)
        hit = fin
    elif anim == "typewriter":
        tags = fad(0)
    elif anim == "glow-pulse":
        fin = 300 * k
        tags = fad(fin)
        if glow:
            period, blur = 900, max(1.0, st["glow_blur"] * em)
            ga = st["glow_alpha"]
            t = 0
            for _ in range(60):
                if t >= tail:
                    break
                mid = min(t + period / 2, tail)
                tags += _t(t, mid, f"\\blur{blur * 1.9:.1f}\\1a{_alpha(ga - 0x30)}\\3a{_alpha(ga - 0x30)}", 0.8)
                end = min(t + period, tail)
                if end > mid:
                    tags += _t(mid, end, f"\\blur{blur:.1f}\\1a{_alpha(ga + 0x30)}\\3a{_alpha(ga + 0x30)}", 1.2)
                t += period
        hit = fin
    return tags, int(hit)


def _fade_override(o: dict, st: dict, dur: int):
    """(fade_in_ms | None, fade_out_ms) from the overlay's fade_in/fade_out, else its style's
    defaults (story), or None to keep the anim's own timing (a None fade-in keeps the anim's
    own fade-in). A style default is squeezed into 80% of a short overlay; an explicit value
    is kept as given (validation keeps the two within the overlay) and a default gives way."""
    fi, fo = o.get("fade_in"), o.get("fade_out")
    din, dout = st.get("fade_in"), st.get("fade_out")
    if fi is None and fo is None and din is None:
        return None
    secs = dur / 1000
    if din is not None and din + dout > 0.8 * secs:
        f = 0.8 * secs / (din + dout)
        din, dout = din * f, dout * f
    explicit_out = fo is not None
    if fo is None:
        fo = dout if dout is not None else OUT_MS / 1000 * min(1.0, dur / 700.0)
    if fi is None:
        fi = din
    if fi is not None and fi + fo > secs:
        if explicit_out:
            fi = max(0.0, secs - fo)
        else:
            fo = max(0.0, secs - fi)
    return (None if fi is None else fi * 1000), fo * 1000


def _layer_events(o: dict, width: int, height: int) -> list[str]:
    st = STYLES[o["style"]]
    em = max(6.0, o["size"] * height)  # size = the font's em, like a design tool's font size
    upper = st.get("upper", False)
    raw = o["text"].upper() if upper else o["text"]
    font = o["font"]
    if st.get("wrap"):  # wrapped reading text: shrink until it fits in max_lines
        for _ in range(60):
            lines = wrap_lines(raw, st["wrap"] * width, em, st["spacing"] * em, font)
            if len(lines) <= st["max_lines"] or em <= 6:
                break
            em *= 0.95
        raw = "\n".join(lines)
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    margin = (st["outline"] + (st["glow_bord"] if st["glow"] else 0)) * em
    # shrink to fit the safe area (5% each side), keeping the outline/glow inside too
    avail_w = width * (1 - 2 * SAFE) - 2 * margin
    w = _text_width(lines, em, st["spacing"] * em, font)
    if w > avail_w > 0:
        em, margin, w = em * avail_w / w, margin * avail_w / w, avail_w
    line_h = em / _em_ratio(font)  # libass line height = the ASS font size
    avail_h = height * (1 - 2 * SAFE)
    if line_h * len(lines) > avail_h:
        f = avail_h / (line_h * len(lines))
        em, margin, w, line_h = em * f, margin * f, w * f, line_h * f
    text_h = line_h * len(lines)
    fs, spacing, outline = line_h, st["spacing"] * em, st["outline"] * em

    if isinstance(o["pos"], str):
        an, fx, fy = POSITIONS[o["pos"]]
        x, y = fx * width, fy * height
    else:  # [x, y] centre: clamp so the whole block stays in the safe area
        an = 5
        lo_x, hi_x = width * SAFE + w / 2 + margin, width * (1 - SAFE) - w / 2 - margin
        lo_y, hi_y = height * SAFE + text_h / 2, height * (1 - SAFE) - text_h / 2
        x = min(max(o["pos"][0] * width, lo_x), hi_x) if lo_x <= hi_x else width / 2
        y = min(max(o["pos"][1] * height, lo_y), hi_y) if lo_y <= hi_y else height / 2

    dur = max(10, int(round((o["end"] - o["start"]) * 1000)))
    def place(sy: float = 0.0) -> str:  # sy: a shadow layer's downward offset
        if o["anim"] == "slide":
            dx, dy = (-0.04 * width, 0) if an in (1, 7) else (0, 0.06 * height)  # stays on-frame
            return (f"\\an{an}\\move({x + dx:.1f},{y + dy + sy:.1f},{x:.1f},{y + sy:.1f},0,"
                    f"{int(300 * min(1, dur / 700))})")
        return f"\\an{an}\\pos({x:.1f},{y + sy:.1f})"

    accent = _ass_color(o["accent"])
    fill = _ass_color(o["color"])
    base = f"\\fn{o['font']}\\fs{fs:.1f}\\fsp{spacing:.2f}\\shad0"
    start, end = _ass_time(o["start"]), _ass_time(o["end"])
    style_name = "Box" if st.get("box") else "Text"
    events = []
    layers = []
    if st["glow"]:
        ga = st["glow_alpha"]
        layers.append(("glow", 0, f"\\bord{st['glow_bord'] * em:.1f}\\blur{st['glow_blur'] * em:.1f}"
                       f"\\1c{accent}\\3c{accent}", {"1a": ga, "3a": ga}))
    box_a = st.get("box_alpha", 0)
    layers.append(("crisp", 1, f"\\bord{outline:.1f}\\1c{fill}\\3c{_ass_color(st['outline_color'])}",
                   {"1a": 0, "3a": box_a}))
    for role, layer, look, alphas in layers:
        glow = role == "glow"
        tags, hit = _anim_tags(o, dur, glow, st, em)
        look += "".join(f"\\{k}{_alpha(v)}" for k, v in alphas.items())
        if o["style"] == "flash":  # white on the way in, settles to the accent after impact
            look = look.replace(f"\\1c{accent}", "\\1c&HFFFFFF&").replace(f"\\3c{accent}", "\\3c&HFFFFFF&") \
                if glow else look.replace(f"\\1c{fill}", "\\1c&HFFFFFF&")
            settle = f"\\1c{accent}\\3c{accent}" if glow else f"\\1c{fill}"
            tags += _t(hit, hit + 260 * min(1, dur / 700), settle)
        body = _typewriter(raw, alphas, dur) if o["anim"] == "typewriter" else escape_text(raw)
        sy = st.get("shadow_dy", 0.0) * em if glow else 0.0
        events.append(f"Dialogue: {layer},{start},{end},{style_name},,0,0,0,,"
                      f"{{{place(sy)}{base}{look}{tags}}}{body}")
    return events


def _typewriter(raw: str, alphas: dict, dur: int) -> str:
    """Reveal characters one by one across the first ~40% of the overlay (capped at 1 s)."""
    chars = [c for c in raw.replace("\r\n", "\n").replace("\r", "\n")]
    visible = [c for c in chars if c not in "\n"]
    span = min(0.4 * dur, 1000.0)
    step = span / max(1, len(visible))
    hidden = "".join(f"\\{k}&HFF&" for k in alphas)
    shown = "".join(f"\\{k}{_alpha(v)}" for k, v in alphas.items())
    out, n = [], 0
    for c in chars:
        if c == "\n":
            out.append("\\N")
            continue
        t0 = int(round(n * step))
        out.append(f"{{{hidden}\\t({t0},{t0 + max(1, int(step))},{shown})}}{_escape_char(c)}")
        n += 1
    return "".join(out)


def build_titles_ass(overlays: list[dict], width: int, height: int) -> str:
    """Complete ASS script (PlayRes = video size) for the given overlays. Raises ValueError."""
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (width, height)):
        raise ValueError("width and height must be positive integers")
    norm = validate_overlays(overlays)
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\n"
        "WrapStyle: 2\nScaledBorderAndShadow: yes\nYCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Text,{DEFAULT_FONT},{max(8, height // 10)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
        "0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n"
        f"Style: Box,{DEFAULT_FONT},{max(8, height // 10)},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
        "0,0,0,0,100,100,0,0,3,0,0,5,0,0,0,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = [e for o in norm for e in _layer_events(o, width, height)]
    return header + "\n".join(events) + "\n"


def subtitles_filter(ass_path) -> str:
    """The ffmpeg filter that burns an ASS file with the bundled fonts (as ops.burn_captions)."""
    return (f"subtitles=filename='{media.escape_filter_path(ass_path)}'"
            f":fontsdir='{media.escape_filter_path(FONTS_DIR)}'")


_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
            "slow", "slower", "veryslow", "placebo")


def burn_text(video_path: str, overlays: list[dict] | None = None, output_path: str = "",
              crf: int = 10, preset: str = "slow", images: list[dict] | None = None) -> dict:
    """Burn animated text overlays (titles, subtitles, slam text, story text) and/or still
    image overlays (PNG logos, end-card art) into an existing video in ONE x264 encode.
    Audio is stream-copied; every frame is kept with its original timing, so fps and frame
    count are unchanged. Times are seconds on the video's timeline (see learn://editing,
    Montage > Text overlays / Image overlays, for the fields). Text draws over the images.
    For a montage, pass the same overlays/images to render_montage instead and skip the
    extra encode."""
    from . import image_overlays
    try:
        src = Path(video_path)
        if not src.is_file():
            raise ValueError(f"video not found: {video_path}")
        if not output_path:
            raise ValueError("output_path required")
        out = Path(output_path)
        if out.resolve() == src.resolve():
            raise ValueError("output_path must differ from video_path")
        if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
            raise ValueError("crf must be an integer 0-51")
        if preset not in _PRESETS:
            raise ValueError(f"unknown x264 preset {preset!r}")
        info = media.probe(str(src))
        if not info["width"] or not info["height"]:
            raise ValueError(f"no video stream in {video_path}")
        if not overlays and not images:
            raise ValueError("overlays required (a non-empty list), or images")
        if overlays:
            validate_overlays(overlays, info["duration"])
            ass = build_titles_ass(overlays, info["width"], info["height"])
        stills = (image_overlays.validate_images(images, info["width"], info["height"], info["duration"])
                  if images else [])
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            cmd = [config.FFMPEG, "-y", "-i", str(src)]
            graph, label = [], "0:v:0"
            if stills:
                args, graph, label = image_overlays.image_graph(stills, 1, label, info["fps"] or 30)
                cmd += args
            if overlays:
                ass_path = Path(tmp) / "titles.ass"
                ass_path.write_text(ass, encoding="utf-8")
                graph.append(f"[{label}]{subtitles_filter(ass_path)}[outv]")  # text on top
            else:
                graph.append(f"[{label}]null[outv]")
            script = Path(tmp) / "graph.txt"
            script.write_text(";\n".join(graph), encoding="utf-8")
            media.run_ff(cmd + ["-filter_complex_script", str(script), "-map", "[outv]", "-map", "0:a?",
                                "-fps_mode", "passthrough",
                                "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                                "-profile:v", "high", "-pix_fmt", "yuv420p", "-c:a", "copy",
                                "-movflags", "+faststart", str(out)])
        res = media.probe(str(out))
        return {"output": str(out), "duration": res["duration"], "fps": res["fps"],
                "width": res["width"], "height": res["height"], "overlays": len(overlays or []),
                "images": len(stills)}
    except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError) as exc:
        return {"error": str(exc)}
