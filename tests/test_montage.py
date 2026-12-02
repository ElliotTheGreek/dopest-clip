import re
import shutil
import subprocess

import pytest

from dopest_clip import config, media
from dopest_clip.montage import build_montage_graph, render_montage


def test_build_montage_graph():
    segments = [
        {'src': 'a', 'in': 1, 'out': 14, 'speed': 6.5},
        {'src': 'b', 'in': 0, 'out': 3},
        {'src': 'a', 'in': 2, 'out': 4},
    ]
    graph = build_montage_graph(segments, 320, 240, 30)
    assert 'setpts=(PTS-STARTPTS)/6.5' in graph
    assert 'concat=n=3:v=1:a=0[catv]' in graph
    assert 'scale=320:240:force_original_aspect_ratio=decrease' in graph
    assert 'pad=320:240:(ow-iw)/2:(oh-ih)/2' in graph


@pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                    reason='ffmpeg and ffprobe required')
def test_render_montage(tmp_path):
    segments = []
    for seconds, speed in [(2, 2.0), (3, 1.0)]:
        clip = str(tmp_path / f'clip{seconds}.mp4')
        media.run_ff([config.FFMPEG, '-f', 'lavfi', '-i',
                      f'testsrc=size=320x240:rate=30:duration={seconds}',
                      '-c:v', 'libx264', '-pix_fmt', 'yuv420p', clip])
        segments.append({'src': clip, 'in': 0, 'out': seconds, 'speed': speed})
    music = str(tmp_path / 'music.wav')
    media.run_ff([config.FFMPEG, '-f', 'lavfi', '-i', 'sine=duration=5', music])
    output = str(tmp_path / 'montage.mp4')
    opts = dict(width=320, height=240, fps=30, music=music)
    result = render_montage(segments, output_path=output, duration=3.5, **opts)
    assert 'error' not in result, result
    assert result['frames'] == 105
    info = media.probe(output)
    assert info['has_audio']
    assert info['duration'] == pytest.approx(3.5, abs=0.05)
    frames = media.run_ff([config.FFPROBE, '-v', 'error', '-select_streams', 'v:0',
                           '-count_frames', '-show_entries', 'stream=nb_read_frames',
                           '-of', 'default=nokey=1:noprint_wrappers=1', output])
    assert int(frames) == 105
    short = tmp_path / 'short.mp4'
    result = render_montage(segments, output_path=str(short), duration=5, **opts)
    assert result['error'].startswith('short by') and result['total'] == 4
    assert not short.exists()


def test_segment_frames_rounds_cumulative_boundaries():
    from dopest_clip.montage import segment_frames
    segs = [{'in': 0, 'out': 1.01}] * 10  # 60.6 frames each at 60 fps
    counts = segment_frames(segs, 60)
    assert sum(counts) == round(10.1 * 60)       # no drift: total matches exactly
    assert set(counts) <= {60, 61}               # each cut within half a frame


def _solid(tmp_path, name, color, seconds, audio=False):
    out = str(tmp_path / f'{name}.mp4')
    cmd = [config.FFMPEG, '-f', 'lavfi', '-i', f'color=c={color}:size=64x48:rate=30:duration={seconds}']
    if audio:
        cmd += ['-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}', '-c:a', 'aac', '-shortest']
    media.run_ff(cmd + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', out])
    return out


def _frame_rgb(video, index, tmp_path):
    png = tmp_path / f'f{index}.png'
    media.run_ff([config.FFMPEG, '-y', '-i', video, '-vf', rf'select=eq(n\,{index})', '-frames:v', '1',
                  '-update', '1', str(png)])
    import subprocess
    return subprocess.run([config.FFMPEG, '-v', 'error', '-i', str(png), '-vf', 'scale=1:1',
                           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                          capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout


@pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                    reason='ffmpeg and ffprobe required')
def test_cut_lands_on_exact_frame_after_speedup(tmp_path):
    red = _solid(tmp_path, 'red', 'red', 3)
    blue = _solid(tmp_path, 'blue', 'blue', 2)
    out = str(tmp_path / 'cut.mp4')
    # 3 s of red at 2x = 1.5 s = 45 frames at 30 fps, then blue
    r = render_montage([{'src': red, 'in': 0, 'out': 3, 'speed': 2}, {'src': blue, 'in': 0, 'out': 2}],
                       output_path=out, duration=2.5, width=64, height=48, fps=30)
    assert 'error' not in r, r
    assert [t['start'] for t in r['timeline']] == [0.0, 1.5]
    def is_red(i):
        px = _frame_rgb(out, i, tmp_path)
        return px[0] > 150 and px[2] < 100
    assert is_red(44) and not is_red(45)


@pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                    reason='ffmpeg and ffprobe required')
def test_clip_audio_follows_speed(tmp_path):
    clip = _solid(tmp_path, 'tone', 'green', 6.5, audio=True)
    out = str(tmp_path / 'fast.mp4')
    r = render_montage([{'src': clip, 'in': 0, 'out': 6.5, 'speed': 6.5}], output_path=out,
                       duration=1.0, width=64, height=48, fps=30, clip_audio=True)
    assert 'error' not in r, r
    info = media.probe(out)
    assert info['has_audio'] and info['duration'] == pytest.approx(1.0, abs=0.05)


def test_bad_input_returns_error(tmp_path):
    assert 'error' in render_montage([{'src': str(tmp_path / 'missing.mp4'), 'in': 0, 'out': 1}],
                                     output_path=str(tmp_path / 'x.mp4'))
    assert 'error' in render_montage([], output_path=str(tmp_path / 'x.mp4'))
    assert 'error' in render_montage([{'src': __file__, 'in': 2, 'out': 1}], output_path=str(tmp_path / 'x.mp4'))


def test_bad_crf_or_preset_returns_error(tmp_path):
    seg = [{'src': __file__, 'in': 0, 'out': 1}]
    assert 'crf' in render_montage(seg, output_path=str(tmp_path / 'x.mp4'), crf=99)['error']
    assert 'preset' in render_montage(seg, output_path=str(tmp_path / 'x.mp4'), preset='nope')['error']


# --- image overlays + extra audio tracks ---------------------------------------------------

needs_ff = pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                              reason='ffmpeg and ffprobe required')


def _png(tmp_path, name='red.png', size=(16, 16), rgba=(255, 0, 0, 255)):
    from PIL import Image
    path = tmp_path / name
    Image.new('RGBA', size, rgba).save(path)
    return str(path)


def _frame_png(video, index, tmp_path):
    png = tmp_path / f'n{index}.png'
    media.run_ff([config.FFMPEG, '-y', '-i', video, '-vf', rf'select=eq(n\,{index})', '-frames:v', '1',
                  '-update', '1', str(png)])
    return png


def _centre_px(video, index, tmp_path):
    return subprocess.run([config.FFMPEG, '-v', 'error', '-i', str(_frame_png(video, index, tmp_path)), '-vf',
                           'crop=4:4:(iw-4)/2:(ih-4)/2,scale=1:1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                          capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout


def _count(video):
    return int(media.run_ff([config.FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                             '-show_entries', 'stream=nb_read_frames', '-of',
                             'default=nokey=1:noprint_wrappers=1', video]))


def _is_red(px):
    return px[0] > 180 and px[2] < 80


def _is_blue(px):
    return px[2] > 180 and px[0] < 80


def _levels(media_path, start, end):
    """(mean_volume, max_volume) in dB of the audio between start and end seconds."""
    err = subprocess.run([config.FFMPEG, '-v', 'info', '-ss', str(start), '-t', str(end - start),
                          '-i', str(media_path), '-vn', '-af', 'volumedetect', '-f', 'null', '-'],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stderr
    mean = float(re.search(r'mean_volume: (-?[\d.]+) dB', err).group(1))
    peak = float(re.search(r'max_volume: (-?[\d.]+) dB', err).group(1))
    return mean, peak


def _tone(tmp_path, name, seconds, freq=440, volume=1.0):
    out = str(tmp_path / name)
    media.run_ff([config.FFMPEG, '-y', '-f', 'lavfi', '-i',
                  f'sine=frequency={freq}:duration={seconds}:sample_rate=44100', '-af', f'volume={volume}', out])
    return out


@needs_ff
def test_image_overlay_fades_alpha_only_inside_window(tmp_path):
    blue = _solid(tmp_path, 'blue', 'blue', 3)
    out = str(tmp_path / 'img.mp4')
    img = {'path': _png(tmp_path), 'start': 1.0, 'end': 2.0, 'fade_in': 0.2, 'fade_out': 0.2, 'width': 0.5}
    r = render_montage([{'src': blue, 'in': 0, 'out': 3}], output_path=out, duration=3, width=64, height=48,
                       fps=30, images=[img], crf=18, preset='ultrafast')
    assert 'error' not in r, r
    assert r['images'] == 1 and r['frames'] == 90
    assert _is_blue(_centre_px(out, 20, tmp_path))   # 0.67 s: before
    assert _is_blue(_centre_px(out, 29, tmp_path))   # 0.97 s: just before
    half = _centre_px(out, 33, tmp_path)             # 1.1 s: half way through the 0.2 s fade-in
    assert not _is_blue(half) and not _is_red(half)
    assert _is_red(_centre_px(out, 45, tmp_path))    # 1.5 s: inside, fully opaque
    assert _is_blue(_centre_px(out, 62, tmp_path))   # 2.07 s: after
    assert _count(out) == 90


@needs_ff
def test_image_alpha_pop_opacity_and_text_on_top(tmp_path):
    from PIL import Image, ImageDraw
    blue = _solid(tmp_path, 'blue', 'blue', 2)
    ring = tmp_path / 'ring.png'  # opaque red square with a transparent centre
    im = Image.new('RGBA', (32, 32), (255, 0, 0, 255))
    ImageDraw.Draw(im).rectangle([8, 8, 23, 23], fill=(0, 0, 0, 0))
    im.save(ring)
    out = str(tmp_path / 'pop.mp4')
    r = render_montage([{'src': blue, 'in': 0, 'out': 2}], output_path=out, duration=2, width=64, height=48,
                       fps=30, crf=18, preset='ultrafast',
                       images=[{'path': str(ring), 'start': 0, 'end': 2, 'anim': 'pop', 'height': 1.0},
                               {'path': _png(tmp_path, 'w.png', rgba=(255, 255, 255, 255)), 'start': 0,
                                'end': 2, 'pos': 'top-left', 'opacity': 0.5}],
                       overlays=[{'text': 'I', 'start': 1.2, 'end': 2, 'style': 'title', 'anim': 'fade',
                                  'size': 0.9, 'accent': '#FFFFFF'}])
    assert 'error' not in r, r
    assert _is_blue(_centre_px(out, 30, tmp_path))       # the PNG's transparent hole shows the source
    assert min(_centre_px(out, 50, tmp_path)) > 200       # text draws over the images
    from PIL import Image as I
    with I.open(_frame_png(out, 30, tmp_path)) as f:
        rgb = f.convert('RGB')
        edge = rgb.getpixel((32, 4))       # the ring's top edge, at full size after the pop
        corner = rgb.getpixel((5, 5))      # half-opaque white over blue at the safe-area corner
    assert edge[0] > 180 and edge[2] < 80
    assert 90 < corner[0] < 170 and corner[2] > 200


def test_image_graph_structure(tmp_path):
    from dopest_clip.image_overlays import image_graph, validate_images
    ims = validate_images([{'path': _png(tmp_path), 'start': 1, 'end': 3, 'width': 0.25},
                           {'path': _png(tmp_path), 'start': 2, 'end': 4, 'anim': 'pop', 'pos': 'bottom-left',
                            'height': 0.1, 'fade_in': 0, 'opacity': 0.5}], 1920, 1080, 5)
    assert (ims[0]['w'], ims[0]['h'], ims[0]['cx'], ims[0]['cy']) == (480, 480, 960, 540)
    assert (ims[1]['w'], ims[1]['h']) == (108, 108)
    # bottom-left: the image's bottom-left corner sits on the 5% safe-area corner
    assert ims[1]['cx'] == pytest.approx(96 + 54) and ims[1]['cy'] == pytest.approx(1026 - 54)
    args, chains, out = image_graph(ims, 3, 'vbase', 60)
    assert args == ['-i', ims[0]['path'], '-i', ims[1]['path']] and out == 'imgv1'
    first = chains[0]
    assert first.startswith('[3:v]scale=480:480:flags=lanczos,format=rgba,loop=loop=120:size=1:start=0,')
    assert 'fade=t=in:st=1:d=0.6:alpha=1' in first and 'fade=t=out:st=2.4:d=0.6:alpha=1' in first
    assert '[vbase][img0]overlay=x=720:y=300:eof_action=pass' in chains[1]
    assert "enable='between(t\\,1\\,3)'" in chains[1]
    assert 'colorchannelmixer=aa=0.5' in chains[2] and 'fade=t=in' not in chains[2]
    assert 'eval=frame' in chains[2]  # pop scales per frame


@pytest.mark.parametrize('bad,msg', [
    ({'path': None}, "'path'"),
    ({'path': 'missing'}, 'not found'),
    ({'start': 2, 'end': 1}, 'start < end'),
    ({'end': 9}, 'beyond the 5 s output'),
    ({'anim': 'spin'}, 'unknown anim'),
    ({'pos': 'middle'}, 'unknown pos'),
    ({'pos': [1.2, 0]}, 'pos must be'),
    ({'width': 0.2, 'height': 0.2}, 'not both'),
    ({'width': 1.5}, 'width must be'),
    ({'height': 0}, 'height must be'),
    ({'end': 1}, 'exceed'),  # default fades 0.6 + 0.6 > 1 s on screen
    ({'fade_in': -1}, '>= 0'),
    ({'opacity': 0}, 'opacity'),
    ({'start_time': 1}, 'unknown field'),
    ({'start': '0'}, "'start' must be a number"),
])
def test_image_validation_errors(tmp_path, bad, msg):
    from dopest_clip.image_overlays import validate_images
    o = {'path': _png(tmp_path), 'start': 0, 'end': 2, **bad}
    if o['path'] == 'missing':
        o['path'] = str(tmp_path / 'missing.png')
    with pytest.raises(ValueError, match=re.escape(msg)):
        validate_images([o], 1920, 1080, 5)


def test_image_must_be_png(tmp_path):
    from PIL import Image
    from dopest_clip.image_overlays import validate_images
    jpg = tmp_path / 'x.jpg'
    Image.new('RGB', (8, 8)).save(jpg)
    with pytest.raises(ValueError, match='not a PNG'):
        validate_images([{'path': str(jpg), 'start': 0, 'end': 2}], 64, 48)
    with pytest.raises(ValueError, match='must be a list'):
        validate_images({'path': str(jpg)}, 64, 48)


@needs_ff
def test_audio_track_starts_at_its_output_time(tmp_path):
    clip = _solid(tmp_path, 'g', 'green', 3)
    tone = _tone(tmp_path, 'tone.wav', 5)
    out = str(tmp_path / 'trk.mp4')
    r = render_montage([{'src': clip, 'in': 0, 'out': 3}], output_path=out, duration=3, width=64, height=48,
                       fps=30, crf=18, preset='ultrafast',
                       audio_tracks=[{'path': tone, 'at': 1.0, 'in': 2.0, 'duration': 1.2}])
    assert 'error' not in r, r
    assert r['audio_tracks'] == 1
    assert _levels(out, 0.0, 0.95)[1] < -80       # silent before at=1.0
    assert _levels(out, 1.05, 2.15)[0] > -40      # loud while it plays
    assert _levels(out, 2.3, 3.0)[1] < -80        # silent after its 1.2 s
    assert media.probe(out)['duration'] == pytest.approx(3, abs=0.05)


@needs_ff
def test_music_at_delays_the_music(tmp_path):
    clip = _solid(tmp_path, 'g', 'green', 3)
    music = _tone(tmp_path, 'music.wav', 4)
    out = str(tmp_path / 'late.mp4')
    r = render_montage([{'src': clip, 'in': 0, 'out': 3}], output_path=out, duration=3, width=64, height=48,
                       fps=30, crf=18, preset='ultrafast', music=music, music_at=1.5)
    assert 'error' not in r, r
    assert _levels(out, 0.0, 1.45)[1] < -80
    assert _levels(out, 1.55, 2.9)[0] > -40


@needs_ff
def test_tracks_mix_over_music_without_normalizing_and_are_limited(tmp_path):
    clip = _solid(tmp_path, 'g', 'green', 3)
    bed = _tone(tmp_path, 'bed.wav', 3, freq=220, volume=0.25)
    hit = _tone(tmp_path, 'hit.wav', 3, freq=660, volume=0.25)
    loud = _tone(tmp_path, 'loud.wav', 1, freq=330)
    out = str(tmp_path / 'mix.mp4')
    r = render_montage([{'src': clip, 'in': 0, 'out': 3}], output_path=out, duration=3, width=64, height=48,
                       fps=30, crf=18, preset='ultrafast', music=bed,
                       audio_tracks=[{'path': hit, 'at': 1.0, 'duration': 0.8, 'fade_in': 0.05, 'fade_out': 0.05},
                                     {'path': loud, 'at': 2.0, 'gain_db': 18}])
    assert 'error' not in r, r
    bed_only = _levels(out, 0.1, 0.9)[0]
    assert bed_only == pytest.approx(_levels(bed, 0.1, 0.9)[0], abs=1.5)  # bed level kept (normalize=0)
    assert _levels(out, 1.1, 1.7)[0] > bed_only + 2                       # the track adds on top
    assert _levels(out, 2.1, 2.9)[1] <= 0.0                               # +18 dB is limited, no clipping


@needs_ff
def test_audio_track_from_a_video_file(tmp_path):
    clip = _solid(tmp_path, 'g', 'green', 2, audio=True)
    out = str(tmp_path / 'v.mp4')
    r = render_montage([{'src': _solid(tmp_path, 'b', 'blue', 2), 'in': 0, 'out': 2}], output_path=out,
                       duration=2, width=64, height=48, fps=30, crf=18, preset='ultrafast',
                       audio_tracks=[{'path': clip, 'at': 0.5}])
    assert 'error' not in r, r
    assert _levels(out, 0.0, 0.45)[1] < -80 and _levels(out, 0.6, 1.9)[0] > -40


@needs_ff
def test_audio_track_and_music_at_errors(tmp_path):
    clip = _solid(tmp_path, 'g', 'green', 2)
    tone = _tone(tmp_path, 't.wav', 1)
    seg = [{'src': clip, 'in': 0, 'out': 2}]

    def err(**kw):
        r = render_montage(seg, output_path=str(tmp_path / 'e.mp4'), width=64, height=48, fps=30, **kw)
        assert not (tmp_path / 'e.mp4').exists()
        return r['error']
    assert 'file not found' in err(audio_tracks=[{'path': str(tmp_path / 'no.wav'), 'at': 0}])
    assert 'at must be in [0, 2)' in err(audio_tracks=[{'path': tone, 'at': 2.5}])
    assert "'at' must be a number" in err(audio_tracks=[{'path': tone}])
    assert 'no audio stream' in err(audio_tracks=[{'path': clip, 'at': 0}])
    assert 'past the end' in err(audio_tracks=[{'path': tone, 'at': 0, 'in': 3}])
    assert 'duration must be > 0' in err(audio_tracks=[{'path': tone, 'at': 0, 'duration': 0}])
    assert 'exceed' in err(audio_tracks=[{'path': tone, 'at': 0, 'fade_in': 0.6, 'fade_out': 0.6}])
    assert 'unknown field' in err(audio_tracks=[{'path': tone, 'at': 0, 'volume': 1}])
    assert 'must be a list' in err(audio_tracks={'path': tone})
    assert 'music_at' in err(music=tone, music_at=2)
    assert 'invalid' in err(music=tone, music_at=-1)
    assert 'beyond' in err(images=[{'path': _png(tmp_path), 'start': 0, 'end': 3}])


@needs_ff
def test_burn_text_with_images_only(tmp_path):
    from dopest_clip.titles import burn_text
    src = _solid(tmp_path, 'blue', 'blue', 2, audio=True)
    out = str(tmp_path / 'logo.mp4')
    r = burn_text(src, output_path=out, crf=18, preset='ultrafast',
                  images=[{'path': _png(tmp_path), 'start': 0.5, 'end': 1.5, 'fade_in': 0.1, 'fade_out': 0.1,
                           'width': 0.5}])
    assert 'error' not in r, r
    assert r['images'] == 1 and r['overlays'] == 0
    assert _is_blue(_centre_px(out, 10, tmp_path)) and _is_red(_centre_px(out, 30, tmp_path))
    assert _is_blue(_centre_px(out, 50, tmp_path))
    assert _count(out) == _count(src) and media.probe(out)['has_audio']
    assert 'or images' in burn_text(src, [], str(tmp_path / 'x.mp4'))['error']


@pytest.mark.skipif(not shutil.which(config.FFMPEG) or not shutil.which(config.FFPROBE),
                    reason='ffmpeg and ffprobe required')
def test_segment_crop_removes_border(tmp_path):
    # a red 64x48 frame with a 16 px blue border all round; cropping the inside fills the output red
    src = str(tmp_path / 'framed.mp4')
    media.run_ff([config.FFMPEG, '-f', 'lavfi', '-i', 'color=c=blue:size=96x80:rate=30:duration=1',
                  '-vf', 'drawbox=x=16:y=16:w=64:h=48:color=red:t=fill', '-c:v', 'libx264',
                  '-pix_fmt', 'yuv420p', src])
    out = str(tmp_path / 'crop.mp4')
    r = render_montage([{'src': src, 'in': 0, 'out': 1, 'crop': [64, 48, 16, 16]}], output_path=out,
                       width=64, height=48, fps=30)
    assert 'error' not in r, r
    px = _frame_rgb(out, 10, tmp_path)
    assert px[0] > 150 and px[2] < 100
    assert 'crop' in render_montage([{'src': src, 'in': 0, 'out': 1, 'crop': [64, 48]}],
                                    output_path=out)['error']
