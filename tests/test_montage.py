import shutil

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
