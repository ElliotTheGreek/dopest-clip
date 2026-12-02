import re
import shutil
import subprocess

import pytest

from dopest_clip import api, config, media
from dopest_clip.montage import render_montage
from dopest_clip.titles import ANIMS, POSITIONS, STYLES, build_titles_ass, burn_text, escape_text

needs_ff = pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                              reason='ffmpeg and ffprobe required')


def _events(ass):
    return [line for line in ass.splitlines() if line.startswith('Dialogue:')]


def _ov(**kw):
    return {'text': 'HELLO', 'start': 1.0, 'end': 3.0, **kw}


def test_header_matches_video_size():
    ass = build_titles_ass([_ov()], 1280, 720)
    assert 'PlayResX: 1280' in ass and 'PlayResY: 720' in ass
    assert 'ScaledBorderAndShadow: yes' in ass
    assert ass.startswith('[Script Info]') and '[Events]' in ass


def test_title_is_glow_layer_under_crisp_layer():
    ev = _events(build_titles_ass([_ov(style='title', accent='#FF8000')], 1920, 1080))
    assert len(ev) == 2
    glow, crisp = ev
    assert glow.startswith('Dialogue: 0,0:00:01.00,0:00:03.00,Text')
    assert crisp.startswith('Dialogue: 1,0:00:01.00,0:00:03.00,Text')
    assert '\\blur' in glow and '\\1c&H0080FF&' in glow and '\\3c&H0080FF&' in glow  # BGR accent
    assert '\\1c&HFFFFFF&' in crisp and '\\an5\\pos(960.0,540.0)' in crisp
    assert '\\fscx180' in crisp  # default anim for title is slam


@pytest.mark.parametrize('style', list(STYLES))
def test_every_style_builds(style):
    ev = _events(build_titles_ass([_ov(style=style)], 1920, 1080))
    assert ev and all(e.endswith('HELLO') for e in ev)
    assert all(f'\\an{POSITIONS[STYLES[style]["pos"]][0]}' in e for e in ev)


def test_style_specifics():
    sub = _events(build_titles_ass([_ov(style='subtitle')], 1920, 1080))
    assert len(sub) == 1 and ',Box,' in sub[0] and '\\fad(' in sub[0]  # boxed, no glow layer
    kick = _events(build_titles_ass([_ov(text='coming soon', style='kicker')], 1920, 1080))
    assert all(e.endswith('COMING SOON') for e in kick)                 # caps
    assert float(re.search(r'\\fsp([\d.]+)', kick[-1]).group(1)) > 5   # spaced out
    flash = _events(build_titles_ass([_ov(style='flash', accent='#00FF00')], 1920, 1080))
    crisp = flash[-1]
    assert '\\1c&HFFFFFF&' in crisp and '\\1c&H00FF00&)' in crisp      # white -> accent
    assert '\\fscx114' in crisp                                         # impact overshoot
    head = _events(build_titles_ass([_ov(style='headline')], 1920, 1080))
    assert '\\fscx60' in head[-1] and '\\fscx108' in head[-1]           # pop


def test_size_overrides_style_and_scales_with_height():
    def fs(ov, h=1080):
        return float(re.search(r'\\fs([\d.]+)', _events(build_titles_ass([ov], 1920, h))[-1]).group(1))
    assert fs(_ov(size=0.2)) > fs(_ov()) > fs(_ov(style='kicker'))
    assert fs(_ov(), 720) == pytest.approx(fs(_ov()) * 720 / 1080, rel=0.01)


_ANIM_CASES = [
    ('fade', '\\fad(250,200)'), ('pop', '\\fscx108'), ('slam', '\\fscx180'),
    ('slide', '\\move('), ('typewriter', '\\1a&HFF&'), ('glow-pulse', '\\t('),
]


def test_anim_cases_cover_all_anims():
    assert {a for a, _ in _ANIM_CASES} == set(ANIMS)


@pytest.mark.parametrize('anim,needle', _ANIM_CASES)
def test_every_anim(anim, needle):
    ev = _events(build_titles_ass([_ov(anim=anim)], 1920, 1080))
    assert any(needle in e for e in ev)
    assert all(re.search(r'\\fad\(\d+,200\)', e) for e in ev)  # every anim fades out at the end


def test_anim_details():
    slide = _events(build_titles_ass([_ov(anim='slide')], 1920, 1080))[-1]
    assert '\\move(960.0,604.8,960.0,540.0,0,300)' in slide and '\\pos(' not in slide
    left = _events(build_titles_ass([_ov(anim='slide', pos='bottom-left')], 1920, 1080))[-1]
    assert '\\move(19.2,1026.0,96.0,1026.0' in left  # left corners slide in from the left
    tw = _events(build_titles_ass([_ov(text='AB\nC', anim='typewriter')], 1920, 1080))[-1]
    assert tw.count('\\t(') == 3 and '\\N' in tw
    # reveal spans the first 40% of a 2 s overlay = 800 ms, 3 letters
    assert '\\t(0,266,' in tw and '\\t(533,799,' in tw
    long_tw = _events(build_titles_ass([{'text': 'ABCD', 'start': 0, 'end': 10, 'anim': 'typewriter'}],
                                       1920, 1080))[-1]
    assert '\\t(750,1000,' in long_tw  # capped at 1 s
    pulse = _events(build_titles_ass([_ov(anim='glow-pulse')], 1920, 1080))
    assert pulse[0].count('\\t(') >= 4 and pulse[1].count('\\t(') == 0


@pytest.mark.parametrize('pos', list(POSITIONS))
def test_named_positions_inside_safe_area(pos):
    crisp = _events(build_titles_ass([_ov(pos=pos, style='subtitle')], 1000, 1000))[-1]
    an, x, y = re.search(r'\\an(\d)\\pos\(([\d.]+),([\d.]+)\)', crisp).groups()
    assert int(an) == POSITIONS[pos][0]
    assert 50 <= float(x) <= 950 and 50 <= float(y) <= 950


def test_xy_position_and_clamping():
    crisp = _events(build_titles_ass([_ov(pos=[0.25, 0.75])], 1920, 1080))[-1]
    assert '\\an5\\pos(480.0,810.0)' in crisp
    edge = _events(build_titles_ass([_ov(pos=[0.0, 1.0])], 1920, 1080))[-1]
    x, y = map(float, re.search(r'\\pos\(([\d.]+),([\d.]+)\)', edge).groups())
    assert x > 0.05 * 1920 + 100 and y < 0.95 * 1080 - 50  # pulled back inside the safe area


def test_long_text_shrinks_to_fit():
    def fs(text):
        return float(re.search(r'\\fs([\d.]+)', _events(build_titles_ass([_ov(text=text)], 1920, 1080))[-1]).group(1))
    assert fs('THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG AGAIN') < fs('HI') * 0.6


def test_text_cannot_inject_tags():
    assert escape_text('{\\b1}x') == '\\{\\\u2060b1\\}x'
    assert escape_text('a\\Nb\nc') == 'a\\\u2060Nb\\Nc'
    ev = _events(build_titles_ass([_ov(text='{\\b1}BOLD{\\pos(0,0)}')], 1920, 1080))
    for e in ev:
        text = e.split('}', 1)[1]  # after the one tag block the builder writes
        assert re.search(r'(?<!\\){', text) is None and '\\b1' not in text.replace('\u2060', '|')


@pytest.mark.parametrize('bad,msg', [
    ({'start': 0, 'end': 1}, "'text'"),
    (_ov(text='   '), "'text'"),
    (_ov(start=2, end=1), 'start < end'),
    (_ov(start=-1), 'start < end'),
    (_ov(end='3'), "'end' must be a number"),
    (_ov(start=float('nan')), "'start' must be a number"),
    (_ov(style='huge'), 'unknown style'),
    (_ov(anim='spin'), 'unknown anim'),
    (_ov(pos='middle'), 'unknown pos'),
    (_ov(pos=[1.5, 0.5]), 'pos must be'),
    (_ov(color='white'), "'color' must be '#RRGGBB'"),
    (_ov(accent='#12345'), "'accent' must be '#RRGGBB'"),
    (_ov(size=0), 'size must be'),
    (_ov(font='Arial,Bold'), 'font must be'),
    (_ov(position='center'), 'unknown field'),
])
def test_validation_errors(bad, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        build_titles_ass([bad], 1920, 1080)


def test_registered_as_render_op():
    assert 'burn_text' in api.OPERATIONS and 'burn_text' in api._RENDER_OPS
    assert api.burn_text in api.GROUPS['editing']


# --- real renders ------------------------------------------------------------------------

def _centre(video, index, tmp_path):
    png = tmp_path / f'c{index}.png'
    media.run_ff([config.FFMPEG, '-y', '-i', video, '-vf', rf'select=eq(n\,{index})', '-frames:v', '1',
                  '-update', '1', str(png)])
    return subprocess.run([config.FFMPEG, '-v', 'error', '-i', str(png), '-vf',
                           'crop=4:4:(iw-4)/2:(ih-4)/2,scale=1:1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                          capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout


def _count_frames(video):
    return int(media.run_ff([config.FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                             '-show_entries', 'stream=nb_read_frames', '-of',
                             'default=nokey=1:noprint_wrappers=1', video]))


def _source(tmp_path, seconds=3, audio=False):
    out = str(tmp_path / 'src.mp4')
    cmd = [config.FFMPEG, '-y', '-f', 'lavfi', '-i', f'color=c=0x101830:size=160x90:rate=30:duration={seconds}']
    if audio:
        cmd += ['-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}', '-c:a', 'aac', '-shortest']
    media.run_ff(cmd + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', out])
    return out


# a huge white "I": its stem covers the frame centre; the dark blue background never is bright
_BIG_I = {'text': 'I', 'start': 1.0, 'end': 2.0, 'style': 'title', 'anim': 'fade', 'size': 0.8,
          'accent': '#FFFFFF'}


def _bright(px):
    return min(px) > 200


@needs_ff
def test_burn_text_shows_title_only_inside_window(tmp_path):
    src = _source(tmp_path, audio=True)
    out = str(tmp_path / 'titled.mp4')
    r = burn_text(src, [_BIG_I], out, crf=18, preset='ultrafast')
    assert 'error' not in r, r
    assert r['overlays'] == 1 and r['width'] == 160 and r['fps'] == 30
    assert not _bright(_centre(out, 25, tmp_path))   # 0.83 s: before
    assert _bright(_centre(out, 45, tmp_path))       # 1.5 s: inside, at rest
    assert not _bright(_centre(out, 65, tmp_path))   # 2.17 s: after
    assert _count_frames(out) == _count_frames(src) == 90
    assert media.probe(out)['has_audio']


@needs_ff
def test_burn_text_errors(tmp_path):
    src = _source(tmp_path)
    assert 'beyond' in burn_text(src, [{**_BIG_I, 'end': 9}], str(tmp_path / 'o.mp4'))['error']
    assert 'unknown style' in burn_text(src, [{**_BIG_I, 'style': 'x'}], str(tmp_path / 'o.mp4'))['error']
    assert 'differ' in burn_text(src, [_BIG_I], src)['error']
    assert 'not found' in burn_text(str(tmp_path / 'nope.mp4'), [_BIG_I], str(tmp_path / 'o.mp4'))['error']
    assert 'overlays required' in burn_text(src, [], str(tmp_path / 'o.mp4'))['error']


@needs_ff
def test_render_montage_with_overlays_keeps_frame_count(tmp_path):
    src = _source(tmp_path)
    out = str(tmp_path / 'montage.mp4')
    overlays = [_BIG_I, {'text': 'every\nstyle {x}', 'start': 0.2, 'end': 0.9, 'style': 'subtitle',
                         'anim': 'typewriter'}]
    r = render_montage([{'src': src, 'in': 0, 'out': 3}], output_path=out, duration=2.5,
                       width=160, height=90, fps=30, overlays=overlays, crf=18, preset='ultrafast')
    assert 'error' not in r, r
    assert r['overlays'] == 2 and r['frames'] == 75
    assert _count_frames(out) == 75
    assert _bright(_centre(out, 45, tmp_path)) and not _bright(_centre(out, 65, tmp_path))
    late = render_montage([{'src': src, 'in': 0, 'out': 3}], output_path=str(tmp_path / 'late.mp4'),
                          duration=1.5, width=160, height=90, fps=30, overlays=[_BIG_I])
    assert 'beyond' in late['error']
    assert not (tmp_path / 'late.mp4').exists()


# --- story style + fade_in/fade_out ------------------------------------------------------

_STORY = ('Long ago, the little workshop on the edge of the valley built nothing but clocks. '
          'Then one morning a crate arrived with no return address.')


def _story(**kw):
    return {'text': _STORY, 'start': 1.0, 'end': 6.0, 'style': 'story', **kw}


def _body_lines(event):
    return event.split('}', 1)[1].split('\\N')


def test_story_style_is_calm_inter_reading_text():
    shadow, crisp = _events(build_titles_ass([_story(text='A quiet start.')], 1920, 1080))
    assert crisp.endswith('A quiet start.')                         # sentence case kept
    assert '\\fnInter' in crisp and ',Text,' in crisp               # regular Inter, no box
    assert '\\fad(700,700)' in crisp and '\\fad(700,700)' in shadow  # gentle default fades
    assert '\\1c&HFFFFFF&' in crisp and '\\bord0.0' in crisp
    assert '\\1c&H000000&' in shadow and '\\blur' in shadow         # soft dark shadow ...
    y_shadow = float(re.search(r'\\pos\([\d.]+,([\d.]+)\)', shadow).group(1))
    assert y_shadow > 540.0 and '\\pos(960.0,540.0)' in crisp       # ... set a little below
    em = 0.048 * 1080
    from dopest_clip.titles import _em_ratio
    fs = float(re.search(r'\\fs([\d.]+)', crisp).group(1))
    assert fs == pytest.approx(em / _em_ratio('Inter'), rel=0.01)


def test_story_wraps_balanced_within_70_percent_and_4_lines():
    from dopest_clip.titles import _text_width
    crisp = _events(build_titles_ass([_story()], 1920, 1080))[-1]
    lines = _body_lines(crisp)
    assert 2 <= len(lines) <= 4
    assert ' '.join(lines) == _STORY                                  # nothing lost, only wrapped
    em = 0.048 * 1080
    widths = [_text_width([s], em, 0, 'Inter') for s in lines]
    assert max(widths) <= 0.70 * 1920
    assert min(widths) > 0.5 * max(widths)                            # balanced, no lonely last word
    short = _events(build_titles_ass([_story(text='One short line.')], 1920, 1080))[-1]
    assert '\\N' not in short
    kept = _events(build_titles_ass([_story(text='First.\nSecond.')], 1920, 1080))[-1]
    assert _body_lines(kept) == ['First.', 'Second.']                # user line breaks are kept


def test_story_too_long_shrinks_to_4_lines():
    long = ' '.join([_STORY] * 4)
    crisp = _events(build_titles_ass([_story(text=long)], 1920, 1080))[-1]
    assert len(_body_lines(crisp)) == 4
    fs = float(re.search(r'\\fs([\d.]+)', crisp).group(1))
    normal = float(re.search(r'\\fs([\d.]+)', _events(build_titles_ass([_story()], 1920, 1080))[-1]).group(1))
    assert fs < normal


def test_story_shadow_colour_follows_accent_and_other_styles_keep_anton():
    shadow = _events(build_titles_ass([_story(accent='#102030')], 1920, 1080))[0]
    assert '\\1c&H302010&' in shadow
    assert '\\fnAnton' in _events(build_titles_ass([_ov(style='headline')], 1920, 1080))[-1]


def test_fade_in_out_override_any_anim():
    fade = _events(build_titles_ass([_ov(anim='fade', fade_in=1.0, fade_out=0.5)], 1920, 1080))
    assert all('\\fad(1000,500)' in e for e in fade)
    pop = _events(build_titles_ass([_ov(anim='pop', fade_out=0.6)], 1920, 1080))[-1]
    assert '\\fad(110,600)' in pop and '\\t(1400,2000,\\fscx92' in pop   # scale-out follows the fade
    story = _events(build_titles_ass([_story(fade_in=1.5)], 1920, 1080))[-1]
    assert '\\fad(1500,700)' in story
    brief = _events(build_titles_ass([_story(end=2.0)], 1920, 1080))[-1]  # 1 s: defaults squeezed
    assert '\\fad(400,400)' in brief


@pytest.mark.parametrize('bad,msg', [
    (_ov(fade_in=-0.1), "'fade_in' must be >= 0"),
    (_ov(fade_out='1'), "'fade_out' must be a number"),
    (_ov(fade_in=1.5, fade_out=1.0), 'exceed its 2 s on screen'),
])
def test_fade_validation_errors(bad, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        build_titles_ass([bad], 1920, 1080)


@needs_ff
def test_story_renders_and_fades(tmp_path):
    src = _source(tmp_path)
    out = str(tmp_path / 'story.mp4')
    # a big story "I" (sentence case, Inter) over the dark source, fading over 0.5 s
    ov = {'text': 'I', 'start': 0.5, 'end': 2.5, 'style': 'story', 'size': 0.9, 'fade_in': 0.5}
    r = burn_text(src, [ov], out, crf=18, preset='ultrafast')
    assert 'error' not in r, r
    assert not _bright(_centre(out, 10, tmp_path))
    assert _bright(_centre(out, 45, tmp_path))
    assert not _bright(_centre(out, 85, tmp_path))
