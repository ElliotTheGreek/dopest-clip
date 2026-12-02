"""Time-based multi-source montage rendering."""

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from . import config, image_overlays, media, titles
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
        crop = 'crop={0}:{1}:{2}:{3},'.format(*s['crop']) if s.get('crop') else ''
        parts.append(
            f"[{inputs[s['src']]}:v]trim=start={s['in']}:end={s['out']},"
            f"setpts=(PTS-STARTPTS)/{s.get('speed', 1.0)},fps={fps},"
            f"tpad=stop_mode=clone:stop=2,trim=end_frame={n},setpts=PTS-STARTPTS,{crop}"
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




AUDIO_RATE = 48000
TRACK_FIELDS = {'path', 'at', 'in', 'duration', 'gain_db', 'fade_in', 'fade_out'}
LIMIT = 0.891  # alimiter ceiling on a mix with audio_tracks: -1 dBFS


def _track_num(t: dict, key: str, i: int, default=None) -> float:
    v = t.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v):
        raise ValueError(f'audio track {i}: {key!r} must be a number, got {v!r}')
    return float(v)


def normalize_tracks(tracks, d: float) -> list[dict]:
    """Validate audio_tracks against an output of d seconds and resolve each one's length on
    the output timeline (cut at the output's end). Raises ValueError."""
    if not isinstance(tracks, (list, tuple)):
        raise ValueError('audio_tracks must be a list of objects')
    out = []
    for i, t in enumerate(tracks):
        if not isinstance(t, dict):
            raise ValueError(f'audio track {i}: must be an object, got {type(t).__name__}')
        extra = set(t) - TRACK_FIELDS
        if extra:
            raise ValueError(f'audio track {i}: unknown field(s) {sorted(extra)} (have: {sorted(TRACK_FIELDS)})')
        path = t.get('path')
        if not isinstance(path, str) or not Path(path).is_file():
            raise ValueError(f'audio track {i}: file not found: {path!r}')
        at, start = _track_num(t, 'at', i), _track_num(t, 'in', i, 0.0)
        gain = _track_num(t, 'gain_db', i, 0.0)
        fade_in, fade_out = _track_num(t, 'fade_in', i, 0.0), _track_num(t, 'fade_out', i, 0.0)
        if not 0 <= at < d:
            raise ValueError(f'audio track {i}: at must be in [0, {d:g}) s (the output), got {at:g}')
        if start < 0 or min(fade_in, fade_out) < 0:
            raise ValueError(f'audio track {i}: in, fade_in and fade_out must be >= 0')
        info = media.probe(path)
        if not info['has_audio']:
            raise ValueError(f'audio track {i}: no audio stream in {path}')
        avail = info['duration'] - start
        if avail <= 0:
            raise ValueError(f"audio track {i}: in={start:g} s is past the end of {Path(path).name} "
                             f"({info['duration']:g} s)")
        length = avail
        if t.get('duration') is not None:
            dur = _track_num(t, 'duration', i)
            if dur <= 0:
                raise ValueError(f'audio track {i}: duration must be > 0, got {dur:g}')
            length = min(length, dur)
        length = min(length, d - at)
        if fade_in + fade_out > length + 1e-6:
            raise ValueError(f'audio track {i}: fade_in + fade_out ({fade_in + fade_out:g} s) exceed '
                             f'the {length:g} s it plays')
        out.append({'path': path, 'at': at, 'in': start, 'length': length, 'gain_db': gain,
                    'fade_in': fade_in, 'fade_out': fade_out, 'mono': _channels(path) == 1})
    return out


def _channels(path: str) -> int:
    """Channel count of the first audio stream (0 if there is none)."""
    out = media.run_ff([config.FFPROBE, '-v', 'error', '-select_streams', 'a:0', '-show_entries',
                        'stream=channels', '-of', 'default=nokey=1:noprint_wrappers=1', path]).split()
    return int(out[0]) if out and out[0].isdigit() else 0


def _std(chain: str, mono: bool = False) -> str:
    """Bring an audio chain to the mix format (48 kHz stereo float). A mono source is copied
    to both sides at full level (the default upmix would drop it 3 dB)."""
    up = ',pan=stereo|c0=c0|c1=c0' if mono else ''
    return f'{chain}{up},aresample={AUDIO_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo'


def _delay(seconds: float) -> str:
    return f',adelay=delays={round(seconds * AUDIO_RATE)}S:all=1' if seconds > 0 else ''


def render_montage(segments: list[dict], output_path: str = '', project_id: str = '',
                   name: str = 'montage', music: str = '', music_in: float = 0.0,
                   duration: float | None = None, width: int = 1920, height: int = 1080,
                   fps: int = 60, music_gain_db: float = 0.0, clip_audio: bool = False,
                   fade_out_s: float = 0.0, crf: int = 10, preset: str = 'slow',
                   overlays: list[dict] | None = None, images: list[dict] | None = None,
                   audio_tracks: list[dict] | None = None, music_at: float = 0.0) -> dict:
    """Join ordered segments {src, in, out, speed?, label?} using source times in seconds.

    Each segment plays for (out-in)/speed seconds. Set duration to cut the tail to
    exactly round(duration*fps) frames; footage short by more than one frame is rejected.
    Supply music (optionally with a start offset into the file, an output start time
    music_at, gain and fade) to replace clip audio, or enable clip_audio to retain
    speed-adjusted sound. Otherwise the bed is silent.
    audio_tracks: extra sounds {path, at, in?, duration?, gain_db?, fade_in?, fade_out?}
    (`at` = output time it starts, `in` = offset into the file; wav or a video's audio)
    mixed over that bed at their own levels (no normalization) through a -1 dBFS limiter.
    Video is constant-quality x264 (crf, default 10 = visually lossless; preset default slow):
    it never drops quality on busy shots the way a bitrate-capped stream does.
    images: still PNGs {path, start, end, pos?, width?, height?, anim?, fade_in?, fade_out?,
    opacity?} faded over the picture (logos, end-card art; see learn://editing).
    overlays: animated text {text, start, end, style?, anim?, pos?, size?, color?, accent?,
    font?, fade_in?, fade_out?} (times on the output timeline, styles title/headline/flash/
    subtitle/kicker/story, anims fade/pop/slam/slide/typewriter/glow-pulse), drawn on top of
    the images. Everything is burned in during this same single encode.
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
            crop = s.get('crop')
            if crop is not None and (not isinstance(crop, (list, tuple)) or len(crop) != 4
                                     or not all(isinstance(v, int) and v >= 0 for v in crop)
                                     or crop[0] < 2 or crop[1] < 2):
                raise ValueError(f'crop must be [w, h, x, y] source pixels for {src}')
            timeline.append({'label': s.get('label', ''), 'src': src, 'in': a, 'out': b,
                             'speed': speed, 'start': total, 'length': length,
                             **({'crop': list(crop)} if crop else {})})
            total += length
        d = total if duration is None else duration
        if not all(map(isfinite, (total, d, music_in, music_gain_db, fade_out_s, music_at))) or d <= 0 \
                or min(music_in, fade_out_s, music_at) < 0:
            raise ValueError('invalid duration or audio parameters')
        if music and music_at >= d:
            raise ValueError(f'music_at ({music_at:g} s) must be before the end of the output ({d:g} s)')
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
        stills = image_overlays.validate_images(images, width, height, d) if images else []
        tracks = normalize_tracks(audio_tracks, d) if audio_tracks else []
        if music and not Path(music).is_file():
            raise ValueError(f'music not found: {music}')
        output = Path(output_path) if output_path else project_dir(project_id) / 'renders' / f'{name}.mp4'
        inputs = _inputs(timeline)
        cmd = [config.FFMPEG, '-y']
        for src in inputs:
            cmd.extend(['-i', src])
        n_in = len(inputs)
        out_chain = f'[catv]fps={fps},tpad=stop_mode=clone:stop=-1,trim=duration={d},setpts=PTS-STARTPTS'
        graph = [build_montage_graph(timeline, width, height, fps)]
        if music:
            cmd.extend(['-ss', str(music_in), '-i', music])
            audio = f'[{n_in}:a]asetpts=PTS-STARTPTS'
            if music_at > 0:
                audio += f',aresample={AUDIO_RATE}' + _delay(music_at)
            audio += f',apad,atrim=duration={d},volume={music_gain_db}dB'
            if fade_out_s:
                fade = min(d, fade_out_s)
                audio += f',afade=t=out:st={d-fade}:d={fade}'
            n_in += 1
        elif clip_audio:
            for i, s in enumerate(timeline):
                graph.append(f"[{inputs[s['src']]}:a]atrim=start={s['in']}:end={s['out']},"
                             f"asetpts=PTS-STARTPTS,{_tempo(s['speed'])},apad,atrim=duration={s['length']}[a{i}]")
            labels = ''.join(f'[a{i}]' for i in range(len(timeline)))
            audio = f'{labels}concat=n={len(timeline)}:v=0:a=1,apad,atrim=duration={d}'
        else:
            audio = f'anullsrc=r={AUDIO_RATE}:cl=stereo,atrim=duration={d}'
        if tracks:
            graph.append(_std(audio, mono=bool(music) and _channels(music) == 1) + '[bed]')
            for k, t in enumerate(tracks):
                cmd.extend(['-ss', str(t['in']), '-t', str(t['length']), '-i', t['path']])
                chain = _std(f'[{n_in}:a]asetpts=PTS-STARTPTS', t['mono']) + f",atrim=duration={t['length']}"
                if t['gain_db']:
                    chain += f",volume={t['gain_db']}dB"
                if t['fade_in']:
                    chain += f",afade=t=in:st=0:d={t['fade_in']}"
                if t['fade_out']:
                    chain += f",afade=t=out:st={t['length'] - t['fade_out']}:d={t['fade_out']}"
                graph.append(chain + _delay(t['at']) + f'[trk{k}]')
                n_in += 1
            mix_in = '[bed]' + ''.join(f'[trk{k}]' for k in range(len(tracks)))
            audio = (f'{mix_in}amix=inputs={len(tracks) + 1}:normalize=0:duration=first:dropout_transition=0,'
                     f'alimiter=limit={LIMIT}:attack=5:release=50:level=0:latency=1,'
                     f'apad,atrim=duration={d}')
        graph.append(audio + '[outa]')
        vlabel = 'vbase'
        graph.append(out_chain + f'[{vlabel}]')  # chain order in a graph is free
        if stills:
            args, chains, vlabel = image_overlays.image_graph(stills, n_in, vlabel, fps)
            cmd.extend(args)
            graph.extend(chains)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            script = Path(tmp) / 'graph.txt'
            if overlays:
                ass_path = Path(tmp) / 'titles.ass'
                ass_path.write_text(ass, encoding='utf-8')
                graph.append(f'[{vlabel}]' + titles.subtitles_filter(ass_path) + '[outv]')  # text on top
            else:
                graph.append(f'[{vlabel}]null[outv]')
            script.write_text(';\n'.join(graph), encoding='utf-8')
            media.run_ff(cmd + ['-filter_complex_script', str(script), '-map', '[outv]', '-map', '[outa]',
                                '-frames:v', str(frames), '-t', str(d), '-c:v', 'libx264', '-preset', preset,
                                '-crf', str(crf), '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-r', str(fps), '-c:a', 'aac',
                                '-b:a', '256k', '-ar', str(AUDIO_RATE), '-movflags', '+faststart', str(output)])
        return {'output': str(output), 'duration': media.probe(str(output))['duration'],
                'frames': frames, 'fps': fps, 'timeline': timeline, 'overlays': len(overlays or []),
                'images': len(stills), 'audio_tracks': len(tracks)}
    except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError) as exc:
        return {'error': str(exc)}
