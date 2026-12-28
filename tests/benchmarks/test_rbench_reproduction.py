"""RBench video-duration preparation and sparse-score alias mapping."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest


def example(name):
    path = Path(__file__).resolve().parents[2] / 'examples/rbench' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def video(path, seconds):
    import av
    import numpy as np

    with av.open(str(path), mode='w') as container:
        stream = container.add_stream('mpeg4', rate=6)
        stream.width, stream.height, stream.pix_fmt = 32, 32, 'yuv420p'
        for index in range(seconds * 6):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index, dtype=np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_prepare_preserves_original_and_records_trimmed_media(tmp_path):
    import shutil
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg required')
    module = example('prepare_videos')
    rows = []
    for seconds in (5, 10):
        path = tmp_path / f'{seconds}.mp4'
        video(path, seconds)
        rows.append({'case_id': str(seconds), 'video': path.name, 'prompt': 'original prompt', 'image': 'frame.jpg'})
    original_hashes = [module.sha256(tmp_path / row['video']) for row in rows]
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps(rows))
    prepared = module.prepare(manifest, tmp_path / 'prepared')
    result = json.loads(prepared.read_text())
    assert [module.sha256(tmp_path / row['video']) for row in rows] == original_hashes
    assert result[0]['video'] == str(tmp_path / '5.mp4')
    assert result[1]['video'] != str(tmp_path / '10.mp4')
    import av
    import numpy as np
    with av.open(str(tmp_path / '10.mp4')) as original, av.open(result[1]['video']) as trimmed:
        for before, after in zip(original.decode(video=0), trimmed.decode(video=0)):
            assert np.array_equal(before.to_ndarray(format='rgb24'), after.to_ndarray(format='rgb24'))
    for row in result:
        assert module.inspect_video(row['video']) == (30, 6)
        assert row['prompt'] == 'original prompt' and row['image'] == 'frame.jpg'
        assert row['evaluation_preprocessing']['frames'] == 30
    # Repeated preparation preserves the source and revalidates outputs.
    assert module.prepare(manifest, tmp_path / 'prepared') == prepared


def test_prepare_rejects_short_video(tmp_path, monkeypatch):
    module = example('prepare_videos')
    monkeypatch.setattr(module, 'preflight', lambda: None)
    video(tmp_path / 'short.mp4', 4)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps([{'case_id': 'a', 'video': 'short.mp4'}]))
    with pytest.raises(ValueError, match='five- or ten-second'):
        module.prepare(manifest, tmp_path / 'prepared')


def test_available_stability_preserves_original_indices(tmp_path):
    module = example('aggregate_available')
    source = tmp_path / 'scores.csv'
    with source.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', 'score', 'option'])
        writer.writeheader()
        writer.writerows([{'name': '0001.jpeg', 'score': 12, 'option': 'A, B'},
                          {'name': '0002.jpeg', 'score': 10, 'option': 'B, C'}])
    target = tmp_path / 'staged/results.csv'
    module.stage_csv(source, target, ['arm_0001', 'arm_0003'],
                     {'arm_0001': '0001', 'arm_0003': '0003'}, module.METRICS[0])
    rows = module.read_csv(target)
    assert [row['name'] for row in rows] == ['0001', '0003']
    assert [row['option'] for row in rows] == ['A, B', 'B, C']
    source.write_text('name,score,option\n0001.jpeg,12,A\n0001.jpeg,12,A\n')
    with pytest.raises(ValueError, match='coverage mismatch'):
        module.stage_csv(source, target, ['arm_0001', 'arm_0003'],
                         {'arm_0001': '0001', 'arm_0003': '0003'}, module.METRICS[0])


def test_preparation_checks_encoder_before_generation(monkeypatch):
    from types import SimpleNamespace
    module = example('prepare_videos')
    monkeypatch.setattr(module.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(stdout='mpeg4'))
    with pytest.raises(ValueError, match='libx264'):
        module.preflight()
