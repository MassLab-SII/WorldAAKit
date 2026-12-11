"""Prepare returned videos for a fixed-duration RBench evaluation; keep originals."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from worldaakit.benchmarks._backends.rbench.official import sha256
from worldaakit.io import read_json, write_json


def preflight():
    result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], check=True,
                            capture_output=True, text=True)
    if 'libx264' not in result.stdout:
        raise ValueError('video preparation requires FFmpeg with the libx264 encoder')


def inspect_video(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = Fraction(stream.average_rate)
        frames = sum(1 for _ in container.decode(stream))
    if fps <= 0 or not frames:
        raise ValueError(f"empty video or invalid FPS: {path}")
    return frames, fps


def prepare(manifest, output, seconds=5):
    if seconds != 5:
        raise ValueError("RBench duration preparation uses five seconds")
    preflight()
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    rows = read_json(manifest)
    names = [row['case_id'] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("duplicate case IDs in video manifest")
    output.mkdir(parents=True, exist_ok=True)
    prepared, evidence = [], []
    for row in rows:
        source = Path(row['video'])
        source = (manifest.parent / source).resolve() if not source.is_absolute() else source.resolve()
        frames, fps = inspect_video(source)
        target_frames = fps * seconds
        if target_frames.denominator != 1:
            raise ValueError(f"five seconds must contain a whole number of frames: {source}")
        target_frames = int(target_frames)
        if frames not in (target_frames, target_frames * 2):
            raise ValueError(f"expected a five- or ten-second video: {source} ({frames} frames at {fps} FPS)")
        original_hash = sha256(source)
        video = source
        if frames > target_frames:
            # Case names are metadata; use a content hash for output filenames.
            video = output / f'{original_hash}-first5s.mp4'
            temporary = video.with_suffix('.part.mp4')
            try:
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-map', '0:v:0',
                                '-frames:v', str(target_frames), '-an', '-c:v', 'libx264', '-crf', '0', '-preset', 'fast', '-threads', '2',
                                str(temporary)], check=True)
                if inspect_video(temporary) != (target_frames, fps):
                    raise ValueError(f"prepared video has unexpected frames or FPS: {temporary}")
                temporary.replace(video)
            finally:
                temporary.unlink(missing_ok=True)
        record = {'case_id': row['case_id'], 'original_video': str(source),
                  'original_sha256': original_hash, 'original_frames': frames,
                  'video': str(video), 'sha256': sha256(video), 'frames': target_frames,
                  'fps': str(fps), 'seconds': seconds}
        prepared.append({**row, 'video': str(video), 'evaluation_preprocessing': record})
        evidence.append(record)
    target = output / 'manifest.json'
    write_json(target, prepared)
    write_json(output / 'preparation.json', {'source_manifest': str(manifest),
               'source_manifest_sha256': sha256(manifest), 'videos': evidence})
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({'manifest': str(prepare(args.manifest, args.output))}))


if __name__ == '__main__':
    main()
