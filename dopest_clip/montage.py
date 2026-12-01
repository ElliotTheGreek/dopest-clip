"""Time-based multi-source montage rendering."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from . import config, media, titles
from .project import project_dir


def _inputs(segments):
    return {src: i for i, src in enumerate(dict.fromkeys(s['src'] for s in segments))}


def segment_frames(segments, fps) -> list[int]:
    """Frame count of each segment, placed on the cumulative output timeline.

    Rounding each segment on its own drifts the later cuts by up to a frame per segment;
    rounding the cumulative boundaries keeps every cut within half a frame of its exact
    output time, so cuts designed on music beats stay on them.
    """
    counts, t = [], 0.0
    for s in segments:
        length = (float(s['out']) - float(s['in'])) / float(s.get('speed', 1.0))
        counts.append(round((t + length) * fps) - round(t * fps))
        t += length
    return counts


def build_montage_graph(segments, width, height, fps) -> str:
    """Build the normalized, concatenated video stream [catv]; each segment is cut to its
    exact frame count (segment_frames), padding with its last frame if the source falls
    a frame short."""
    inputs = _inputs(segments)
    parts = []
    for i, (s, n) in enumerate(zip(segments, segment_frames(segments, fps))):
        parts.append(
            f"[{inputs[s['src']]}:v]trim=start={s['in']}:end={s['out']},"
            f"setpts=(PTS-STARTPTS)/{s.get('speed', 1.0)},fps={fps},"
            f"tpad=stop_mode=clone:stop=2,trim=end_frame={n},setpts=PTS-STARTPTS,"
            f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
            f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{i}]'
        )
    labels = ''.join(f'[v{i}]' for i in range(len(segments)))
    parts.append(f'{labels}concat=n={len(segments)}:v=1:a=0[catv]')
    return ';'.join(parts)


def _tempo(speed):
    factors = []
    while speed > 2:
        factors.append(2)
        speed /= 2
    while speed < 0.5:
        factors.append(0.5)
        speed *= 2
    return ','.join(f'atempo={f}' for f in [*factors, speed])


def render_montage(segments: list[dict], output_path: str = '', project_id: str = '',
                   name: str = 'montage', music: str = '', music_in: float = 0.0,
                   duration: float | None = None, width: int = 1920, height: int = 1080,
                   fps: int = 60, music_gain_db: float = 0.0, clip_audio: bool = False,
                   fade_out_s: float = 0.0, crf: int = 10, preset: str = 'slow',
                   overlays: list[dict] | None = None) -> dict:
    """Join ordered segments {src, in, out, speed?, label?} using source times in seconds.

    Each segment plays for (out-in)/speed seconds. Set duration to cut the tail to
    exactly round(duration*fps) frames; footage short by more than one frame is rejected.
    Supply music (optionally with a start offset, gain and fade) to replace clip audio,
    or enable clip_audio to retain speed-adjusted sound. Otherwise the track is silent.
    Video is constant-quality x264 (crf, default 10 = visually lossless; preset default slow):
    it never drops quality on busy shots the way a bitrate-capped stream does.
    overlays: animated text {text, start, end, style?, anim?, pos?, size?, color?, accent?,
    font?} (times on the output timeline, styles title/headline/flash/subtitle/kicker, anims
    fade/pop/slam/slide/typewriter/glow-pulse) burned in during this same encode.
    """
    if not output_path and not project_id:
        return {'error': 'output_path or project_id required'}
    timeline = []
    total = 0.0
    try:
        if not segments or not all(isinstance(n, int) and n > 0 for n in (fps, width, height)):
            raise ValueError('segments and positive integer dimensions and fps required')
        for s in segments:
            src = str(s['src'])
            if not Path(src).is_file():
                raise ValueError(f'source not found: {src}')
            a, b, speed = map(float, (s['in'], s['out'], s.get('speed', 1)))
            if not all(map(isfinite, (a, b, speed))) or not 0 <= a < b or speed <= 0:
                raise ValueError(f'invalid interval or speed for {src}')
            length = (b - a) / speed
            timeline.append({'label': s.get('label', ''), 'src': src, 'in': a, 'out': b,
                             'speed': speed, 'start': total, 'length': length})
            total += length
        d = total if duration is None else duration
        if not all(map(isfinite, (total, d, music_in, music_gain_db, fade_out_s))) or d <= 0 or min(music_in, fade_out_s) < 0:
            raise ValueError('invalid duration or audio parameters')
        if total < d - 1 / fps:
            return {'error': f'short by {d-total:.3f} s', 'total': total}
        frames = round(d * fps)
        if not frames:
            raise ValueError('duration rounds to zero frames')
        if not isinstance(crf, int) or not 0 <= crf <= 51:
            raise ValueError('crf must be an integer 0-51')
        if preset not in ('ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium',
                          'slow', 'slower', 'veryslow', 'placebo'):
            raise ValueError(f'unknown x264 preset {preset!r}')
        if overlays:
            titles.validate_overlays(overlays, d)
            ass = titles.build_titles_ass(overlays, width, height)
        output = Path(output_path) if output_path else project_dir(project_id) / 'renders' / f'{name}.mp4'
        inputs = _inputs(timeline)
        cmd = [config.FFMPEG, '-y']
        for src in inputs:
            cmd.extend(['-i', src])
        out_chain = f'[catv]fps={fps},tpad=stop_mode=clone:stop=-1,trim=duration={d},setpts=PTS-STARTPTS'
        graph = [build_montage_graph(timeline, width, height, fps)]
        if music:
            if not Path(music).is_file():
                raise ValueError(f'music not found: {music}')
            cmd.extend(['-ss', str(music_in), '-i', music])
            audio = f'[{len(inputs)}:a]asetpts=PTS-STARTPTS,apad,atrim=duration={d},volume={music_gain_db}dB'
            if fade_out_s:
                fade = min(d, fade_out_s)
                audio += f',afade=t=out:st={d-fade}:d={fade}'
        elif clip_audio:
            for i, s in enumerate(timeline):
                graph.append(f"[{inputs[s['src']]}:a]atrim=start={s['in']}:end={s['out']},"
                             f"asetpts=PTS-STARTPTS,{_tempo(s['speed'])},apad,atrim=duration={s['length']}[a{i}]")
            labels = ''.join(f'[a{i}]' for i in range(len(timeline)))
            audio = f'{labels}concat=n={len(timeline)}:v=0:a=1,apad,atrim=duration={d}'
        else:
            audio = f'anullsrc=r=48000:cl=stereo,atrim=duration={d}'
        graph.append(audio + '[outa]')
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            script = Path(tmp) / 'graph.txt'
            if overlays:
                ass_path = Path(tmp) / 'titles.ass'
                ass_path.write_text(ass, encoding='utf-8')
                out_chain += ',' + titles.subtitles_filter(ass_path)
            graph.append(out_chain + '[outv]')  # chain order in a graph is free
            script.write_text(';\n'.join(graph), encoding='utf-8')
            media.run_ff(cmd + ['-filter_complex_script', str(script), '-map', '[outv]', '-map', '[outa]',
                                '-frames:v', str(frames), '-t', str(d), '-c:v', 'libx264', '-preset', preset,
                                '-crf', str(crf), '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-r', str(fps), '-c:a', 'aac',
                                '-b:a', '256k', '-ar', '48000', '-movflags', '+faststart', str(output)])
        return {'output': str(output), 'duration': media.probe(str(output))['duration'],
                'frames': frames, 'fps': fps, 'timeline': timeline, 'overlays': len(overlays or [])}
    except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError) as exc:
        return {'error': str(exc)}
