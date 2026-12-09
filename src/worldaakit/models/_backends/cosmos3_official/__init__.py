"""Model-owned Cosmos export: optionally exclude the conditioning frame."""
import json
from pathlib import Path
import subprocess


def scoring_video(source, frames, fps, ffmpeg, ffprobe):
    """Keep frames 1..N-1 at the native rate; never stretch generated motion."""
    source = Path(source)
    def probe(path):
        value = json.loads(subprocess.check_output([
            str(ffprobe), '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_read_frames,avg_frame_rate', '-of', 'json', str(path)], text=True))
        stream = value['streams'][0]
        a, b = stream['avg_frame_rate'].split('/')
        return int(stream['nb_read_frames']), float(a) / float(b)
    if probe(source) != (frames, fps):
        raise ValueError('Cosmos native video frame count/FPS differs from the request')
    output = source.with_name('export.mp4')
    if output.is_file():
        if probe(output) != (frames - 1, fps):
            raise ValueError('Cached Cosmos export has incorrect frames/FPS')
        return output
    temporary = source.with_name('export.part.mp4')
    subprocess.run([str(ffmpeg), '-v', 'error', '-y', '-i', str(source),
                    '-vf', f'trim=start_frame=1:end_frame={frames},setpts=PTS-STARTPTS',
                    '-an', '-c:v', 'libopenh264', '-pix_fmt', 'yuv420p', str(temporary)], check=True)
    if probe(temporary) != (frames - 1, fps):
        raise ValueError('Cosmos export did not preserve native frame timing')
    temporary.replace(output)
    return output
