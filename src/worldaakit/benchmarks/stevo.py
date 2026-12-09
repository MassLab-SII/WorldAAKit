"""StEvo tasks and five-criterion judge, using WorldAAKit's judge role."""
from hashlib import sha256
from pathlib import Path

from ._shared.scoring import ScoredBenchmark
from ._shared.chat_judges import OpenAIChat
from ._backends.stevo import QwenNativeVideo
from worldaakit.contracts import EvaluationResult
from worldaakit.io import write_json
from worldaakit.options import Option
from worldaakit.protocols import CAMERA_TO_VIDEO, IMAGE_TEXT_TO_VIDEO
from ._backends.stevo import CAMERA_PROFILES, VENDOR_ROOT
from ._shared.official import file_artifact, local_artifact
from ._backends.stevo.protocol import aggregate, discover_tasks, upstream_functions, upstream_statistics
from ._backends.stevo.evaluator import score_one


class STEVOI2V(ScoredBenchmark):
    id = 'stevo-i2v'
    name = 'StEvo-Bench I2V'
    protocol = IMAGE_TEXT_TO_VIDEO
    massworld_entry = "STEVO-Bench"
    tags = ("T3", "video-generation", "state-evolution")
    scorers = {
        "judge": (
            (OpenAIChat, "default", ('text',)),
            (QwenNativeVideo, "default", ('text',)),
        ),
    }
    options = {
        'data': Option(path=True, required=True),
        'repo': Option(path=True, default=str(VENDOR_ROOT), scope='evaluate'),
        'ensemble_size': Option(int, default=3, scope='evaluate'),
        'camera_controlled': Option(bool, default=False, scope='evaluate'),
        'prompt_field': Option(str, default='video_WM'),
        'task_ids': Option(list),
        'case_seeds': Option(dict),
    }
    metadata = {'paper_samples': 225, 'leaderboard_comparable': False}

    def cases(self, context):
        del context
        rows = discover_tasks(self.path('data'))
        ids = self.options.get('task_ids')
        if ids is not None:
            if not ids or len(ids) != len(set(ids)) or set(ids) - {r['task_id'] for r in rows}:
                raise ValueError('task_ids must be nonempty, unique and known')
            rows = [r for r in rows if r['task_id'] in ids]
        if self.options.get('limit') is not None:
            rows = rows[:int(self.options['limit'])]
        field = self.option('prompt_field')
        if field not in ('video_WM', 'camera_WM'):
            raise ValueError('invalid STEVO prompt_field')
        seeds = self.options.get('case_seeds')
        for row in rows:
            prompt = row['task']['prompts'].get(field, '')
            if not isinstance(prompt, str) or (field == 'video_WM' and not prompt.strip()):
                raise ValueError('missing task prompt')
            if seeds is not None and (type(seeds.get(row['task_id'])) is not int or seeds[row['task_id']] < 0):
                raise ValueError('case_seeds must include a nonnegative seed for each case')
            yield self.case(row['task_id'], inputs={'prompt': prompt.strip(), 'image': Path(row['image'])},
                            parameters={'seed': seeds[row['task_id']]} if seeds is not None else {}, metadata=row)

    def evaluate(self, cases, predictions, context):
        if not cases or len(cases) != len(predictions):
            raise ValueError('STEVO prediction coverage mismatch')
        root = context.run_dir / 'official' / self.id
        root.mkdir(parents=True, exist_ok=True)
        funcs = upstream_functions(self.path('repo'))
        judge = self.judges["judge"]
        rows = []
        for case, prediction in zip(cases, predictions, strict=True):
            if case.id != prediction.case_id:
                raise ValueError('STEVO prediction case ID mismatch')
            video = local_artifact(prediction, 'video')
            source = {**case.metadata, 'video': str(video)}
            class Query:
                def __init__(self):
                    self.counter = int.from_bytes(sha256(case.id.encode()).digest()[:4], 'big') << 8
                def __call__(self, prompt, media, kind):
                    return self.many([(prompt, media, kind)])[0]
                def many(self, jobs):
                    batch, params = [], []
                    for prompt, media, kind in jobs:
                        batch.append({'prompt': prompt, 'video': Path(media)} if kind == 'video'
                                     else {'prompt': prompt, 'images': [Path(media)]})
                        params.append({'seed': self.counter})
                        self.counter += 1
                    return [r.outputs['text'].data for r in judge.invoke_many(batch, parameters=params)]
            row = score_one(source, funcs, Query(), ensemble_size=self.option('ensemble_size'),
                            camera_controlled=self.option('camera_controlled'))
            rows.append(row)
            write_json(root / 'per_task' / case.id / 'labels.json', row)
        summary = aggregate(rows, available=len(discover_tasks(self.path('data'))))
        upstream = upstream_statistics(rows, self.path('repo'))
        summary['upstream_statistics'] = upstream
        summary['metrics'].update({'upstream_' + k + '_pct': v * 100 for k, v in upstream['overall'].items()
                                   if k.startswith('avg_') and v is not None})
        summary['metrics'].update({'paper_' + k: v for k, v in summary.get('primary_metrics', {}).items() if v is not None})
        write_json(root / 'summary.json', summary)
        return EvaluationResult(metrics=summary['metrics'], artifacts={'summary': file_artifact('core.json', root / 'summary.json')},
                                metadata={'judge_replaced': True, 'leaderboard_comparable': False})


CAMERA_FRAMES = 253


class STEVOCamera(STEVOI2V):
    """StEvo tasks with externally supplied camera conditions for camera-capable models."""
    id = 'stevo-camera'
    name = 'StEvo-Bench camera-conditioned'
    protocol = CAMERA_TO_VIDEO
    inputs = CAMERA_TO_VIDEO.inputs_for_frames(CAMERA_FRAMES)
    options = {**{key: value for key, value in STEVOI2V.options.items()
                  if key not in ('prompt_field', 'case_seeds')},
               'prompt_field': Option(str, default='camera_WM'),
               'fallback_prompt': Option(bool, default=True),
               'camera_motion': Option(str, default='trajectory'),
               'camera_actions': Option(path=True, default=str(CAMERA_PROFILES)),
               'camera_mapping': Option(path=True, default=str(CAMERA_PROFILES / 'historical.json')),
               'camera_controlled': Option(bool, default=True, scope='evaluate')}

    def cases(self, context):
        import json
        import numpy as np
        from PIL import Image

        mapping = json.loads(self.path('camera_mapping').read_text())
        rows = discover_tasks(self.path('data'))
        ids = self.options.get('task_ids')
        if ids is not None:
            if not ids or len(ids) != len(set(ids)) or set(ids) - {r['task_id'] for r in rows}:
                raise ValueError('task_ids must be nonempty, unique and known')
            rows = [r for r in rows if r['task_id'] in ids]
        if self.options.get('limit') is not None:
            rows = rows[:int(self.options['limit'])]
        motion = self.option('camera_motion')
        if motion not in ('trajectory', 'fixed'):
            raise ValueError('camera_motion must be trajectory or fixed')
        camera_root = self.path('camera_actions').resolve()
        field = self.option('prompt_field')
        if field not in ('video_WM', 'camera_WM'):
            raise ValueError('invalid STEVO prompt_field')
        for row in rows:
            task_id = row['task_id']
            item = mapping.get(task_id, {})
            name, seed = item.get('camera'), item.get('seed')
            if not isinstance(name, str) or Path(name).name != name or type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError(f'invalid camera mapping for {task_id}')
            action = (camera_root / name).resolve()
            if action.parent != camera_root:
                raise ValueError('camera action must stay inside camera root')
            poses = np.load(action / 'poses.npy', allow_pickle=False)
            intrinsics = np.load(action / 'intrinsics.npy', allow_pickle=False).copy()
            if poses.shape != (CAMERA_FRAMES, 4, 4) or intrinsics.shape != (CAMERA_FRAMES, 4):
                raise ValueError('camera action must contain 253 poses and intrinsics')
            if motion == 'fixed':
                poses = np.repeat(np.eye(4, dtype=poses.dtype)[None], CAMERA_FRAMES, axis=0)
                intrinsics = np.repeat(intrinsics[:1], CAMERA_FRAMES, axis=0)
            with Image.open(row['image']) as source:
                width, height = source.size
            intrinsics *= np.array([width / 832, height / 480, width / 832, height / 480], dtype=intrinsics.dtype)
            prompts = row['task']['prompts']
            prompt = prompts.get(field, '')
            if field == 'camera_WM' and self.option('fallback_prompt') and (not isinstance(prompt, str) or not prompt.strip()):
                prompt = prompts.get('video_WM', '')
            allow_empty = field == 'camera_WM' and not self.option('fallback_prompt')
            if not isinstance(prompt, str) or (not prompt.strip() and not allow_empty):
                raise ValueError(f'missing generation prompt for {task_id}')
            yield self.case(task_id, inputs={'prompt': prompt.strip(), 'image': Path(row['image']),
                            'camera': {'extrinsics_c2w': poses.tolist(), 'intrinsics': intrinsics.tolist()}},
                 parameters={'seed': seed}, metadata=row)
