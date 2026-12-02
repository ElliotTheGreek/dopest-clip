"""Timed still-image overlays (logos, badges, end-card art) composited in the same ffmpeg graph.

Each image is one extra input: the PNG is scaled ONCE, then looped for exactly its window,
timestamped onto the output timeline, alpha-faded (`format=rgba,fade=...:alpha=1`) and laid
over the picture with `overlay` enabled only inside [start, end]. Text overlays (titles.py)
are burned AFTER the images, so text always draws on top.

Image fields (times are seconds on the OUTPUT timeline):
  path        required; a PNG (its alpha channel is respected)
  start, end  required, 0 <= start < end <= the video's duration
  pos         [x, y] fractions of the frame for the image CENTRE, or a named position
              (center | upper | lower | top-left | top-right | bottom-left | bottom-right,
              anchored like titles: "lower" = bottom edge at 90% height)   (default center)
  width       fraction of the frame width  } give at most one; aspect is kept.
  height      fraction of the frame height } neither: the PNG's own pixel size
  anim        fade (default) | pop (fades in while scaling 85% -> 100%, eased out)
  fade_in, fade_out   seconds (default 0.6 each); fade_in + fade_out <= end - start
  opacity     0 < opacity <= 1 (default 1)
"""

from math import isfinite
from pathlib import Path

from .titles import POSITIONS

FIELDS = {"path", "start", "end", "pos", "width", "height", "anim", "fade_in", "fade_out", "opacity"}
ANIMS = ("fade", "pop")
DEFAULT_FADE = 0.6
POP_FROM = 0.85     # pop: starting scale
POP_MIN_S = 0.35    # pop: scale-in length when fade_in is shorter


def _num(o: dict, key: str, i: int, default=None) -> float:
    v = o.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v):
        raise ValueError(f"image {i}: '{key}' must be a number, got {v!r}")
    return float(v)


def _png_size(path: Path, i: int) -> tuple[int, int]:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as im:
            if im.format != "PNG":
                raise ValueError(f"image {i}: {path.name} is {im.format}, not a PNG")
            return im.size
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"image {i}: cannot read {path}: {exc}") from exc


def normalize_image(o: dict, i: int, width: int, height: int, duration: float | None = None) -> dict:
    """Validate one image overlay and resolve its pixel size and centre. Raises ValueError."""
    if not isinstance(o, dict):
        raise ValueError(f"image {i}: must be an object, got {type(o).__name__}")
    extra = set(o) - FIELDS
    if extra:
        raise ValueError(f"image {i}: unknown field(s) {sorted(extra)} (have: {sorted(FIELDS)})")
    path = o.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"image {i}: 'path' must be a PNG file path")
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"image {i}: not found: {path}")
    iw, ih = _png_size(p, i)
    start, end = _num(o, "start", i), _num(o, "end", i)
    if start < 0 or end <= start:
        raise ValueError(f"image {i}: need 0 <= start < end, got start={start:g} end={end:g}")
    if duration is not None and end > duration + 1e-6:
        raise ValueError(f"image {i} ends at {end:g} s, beyond the {duration:g} s output")
    anim = o.get("anim", "fade")
    if anim not in ANIMS:
        raise ValueError(f"image {i}: unknown anim {anim!r} (have: {', '.join(ANIMS)})")
    fade_in = _num(o, "fade_in", i, DEFAULT_FADE)
    fade_out = _num(o, "fade_out", i, DEFAULT_FADE)
    if min(fade_in, fade_out) < 0:
        raise ValueError(f"image {i}: fade_in and fade_out must be >= 0 seconds")
    if fade_in + fade_out > end - start + 1e-9:
        raise ValueError(f"image {i}: fade_in + fade_out ({fade_in + fade_out:g} s) exceed its "
                         f"{end - start:g} s on screen")
    opacity = _num(o, "opacity", i, 1.0)
    if not 0 < opacity <= 1:
        raise ValueError(f"image {i}: opacity must be in (0, 1], got {opacity:g}")
    if o.get("width") is not None and o.get("height") is not None:
        raise ValueError(f"image {i}: give width OR height (the aspect ratio is kept), not both")
    if o.get("width") is not None:
        f = _num(o, "width", i)
        if not 0 < f <= 1:
            raise ValueError(f"image {i}: width must be a fraction of the frame width in (0, 1], got {f:g}")
        w = f * width
        h = w * ih / iw
    elif o.get("height") is not None:
        f = _num(o, "height", i)
        if not 0 < f <= 1:
            raise ValueError(f"image {i}: height must be a fraction of the frame height in (0, 1], got {f:g}")
        h = f * height
        w = h * iw / ih
    else:
        w, h = float(iw), float(ih)
    w, h = max(2, int(round(w / 2)) * 2), max(2, int(round(h / 2)) * 2)  # even: clean chroma
    pos = o.get("pos", "center")
    if isinstance(pos, str):
        if pos not in POSITIONS:
            raise ValueError(f"image {i}: unknown pos {pos!r} (have: {', '.join(POSITIONS)} or [x, y])")
        an, fx, fy = POSITIONS[pos]
        # numpad alignment: the named point is that corner/edge of the image
        ax = (0.0, 0.5, 1.0)[(an - 1) % 3]
        ay = 1.0 if an <= 3 else (0.5 if an <= 6 else 0.0)
        cx, cy = fx * width + (0.5 - ax) * w, fy * height + (0.5 - ay) * h
    elif (isinstance(pos, (list, tuple)) and len(pos) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in pos)):
        cx, cy = pos[0] * width, pos[1] * height
    else:
        raise ValueError(f"image {i}: pos must be a name or [x, y] fractions in 0..1, got {pos!r}")
    return {"path": str(p), "start": start, "end": end, "anim": anim, "fade_in": fade_in,
            "fade_out": fade_out, "opacity": opacity, "w": w, "h": h, "cx": cx, "cy": cy}


def validate_images(images, width: int, height: int, duration: float | None = None) -> list[dict]:
    if not isinstance(images, (list, tuple)):
        raise ValueError("images must be a list of objects")
    return [normalize_image(o, i, width, height, duration) for i, o in enumerate(images)]


def _g(v: float) -> str:
    return f"{v:.6g}"


def image_graph(images: list[dict], first_input: int, base: str, fps: float, tag: str = "img"):
    """ffmpeg input args + filter chains laying the normalized `images` over the stream
    labelled `base`. Image k is input first_input + k. Returns (args, chains, out_label)."""
    args, chains, cur = [], [], base
    for k, im in enumerate(images):
        n = max(1, round((im["end"] - im["start"]) * fps)) + 1
        s, e = im["start"], im["end"]
        chain = (f"[{first_input + k}:v]scale={im['w']}:{im['h']}:flags=lanczos,format=rgba")
        if im["opacity"] < 1:
            chain += f",colorchannelmixer=aa={_g(im['opacity'])}"
        # one decoded + scaled frame, repeated for the window, stamped on the output timeline
        chain += f",loop=loop={n - 1}:size=1:start=0,setpts=N/({_g(fps)}*TB)+{_g(s)}/TB"
        if im["fade_in"] > 0:
            chain += f",fade=t=in:st={_g(s)}:d={_g(im['fade_in'])}:alpha=1"
        if im["fade_out"] > 0:
            chain += f",fade=t=out:st={_g(e - im['fade_out'])}:d={_g(im['fade_out'])}:alpha=1"
        x, y = f"{_g(im['cx'] - im['w'] / 2)}", f"{_g(im['cy'] - im['h'] / 2)}"
        if im["anim"] == "pop":
            # scale POP_FROM -> 1 with an ease-out cubic; the same factor centres the overlay
            p = _g(max(im["fade_in"], POP_MIN_S))
            f = f"({_g(POP_FROM)}+{_g(1 - POP_FROM)}*(1-pow(1-clip((t-{_g(s)})/{p}\\,0\\,1)\\,3)))"
            chain += (f",scale=w='2*trunc({im['w']}*{f}/2)':h='2*trunc({im['h']}*{f}/2)'"
                      f":eval=frame:flags=bilinear")
            x = f"'{_g(im['cx'])}-2*trunc({im['w']}*{f}/2)/2'"
            y = f"'{_g(im['cy'])}-2*trunc({im['h']}*{f}/2)/2'"
        label = f"{tag}{k}"
        chains.append(chain + f"[{label}]")
        nxt = f"{tag}v{k}"
        chains.append(f"[{cur}][{label}]overlay=x={x}:y={y}:eof_action=pass:format=auto"
                      f":enable='between(t\\,{_g(s)}\\,{_g(e)})'[{nxt}]")
        cur = nxt
        args += ["-i", im["path"]]
    return args, chains, cur
