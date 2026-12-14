"""StEvo benchmark tests: adapter integration, retries, paper aggregation, Qwen video judge, and camera matrix."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worldaakit.benchmarks._backends.stevo.qwen_judge import qwen_video_body, validate_model_listing
from worldaakit.benchmarks._backends.stevo import protocol
from worldaakit.benchmarks._backends.stevo.evaluator import score_one
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.registry import Registry


class FakeJudge:
    def __init__(self, always_invalid=False):
        self.attempts = 0
        self.always_invalid = always_invalid

    def __call__(self, prompt, media, kind):
        return 'Process: the object changes.'

    def many(self, jobs):
        result = []
        for prompt, _, _ in jobs:
            if prompt == 'artifact':
                self.attempts += 1
                if self.always_invalid or self.attempts == 1:
                    result.append('{"artifact": true/false placeholder"}')
                    continue
            if prompt == 'state_evol':
                result.append('VERDICT: Yes')
            else:
                result.append(json.dumps({prompt: True}))
        return result


FUNCS = {
    '_compute_requested_fields': lambda *args, **kwargs: ('trigger', 'occlusion'),
    'build_occlusion_judge_prompt': lambda _: 'occlusion_done',
    'build_trigger_judge_prompt': lambda _: 'trigger_applied',
    'build_artifact_judge_prompt': lambda *_: 'artifact',
    'build_coherence_judge_prompt': lambda _: 'coherence',
    'build_se_predict_prompt': lambda _: 'predict',
    '_parse_process_line': lambda _: 'object changes',
    'build_se_verify_prompt': lambda *args, **kwargs: 'state_evol',
}
ROW = {'task_id': 'example', 'video': 'video.mp4', 'image': 'image.png',
       'task': {'level': 'test', 'prompts': {'video_WM': 'prompt'},
                'evaluation': {'init2final_edit_prompt': 'edit'}}}


class InvalidResponseRetryTest(unittest.TestCase):
    def test_only_invalid_response_is_retried(self):
        judge = FakeJudge()
        result = score_one(ROW, FUNCS, judge)
        self.assertEqual(judge.attempts, 4)  # three votes plus one retry
        self.assertEqual(len(result['calls']), 16)
        self.assertEqual(result['votes']['artifact'], [True, True, True])

    def test_persistently_invalid_response_fails_after_three_attempts(self):
        judge = FakeJudge(always_invalid=True)
        with self.assertRaisesRegex(ValueError, 'invalid judge JSON for artifact'):
            score_one(ROW, FUNCS, judge)
        self.assertEqual(judge.attempts, 5)  # three initial votes plus two retries


class StevoMainIntegrationTest(unittest.TestCase):
    def test_discover_and_plan_with_native_i2v_model(self):
        registry = Registry.discover()
        benchmark = registry.benchmark('stevo-i2v')
        self.assertEqual(benchmark.protocol, 'generation.image_text_to_video')
        self.assertIn('judge', benchmark.scorers)
        self.assertIn('wan2.2-i2v-a14b-official', registry.model_ids())

    def test_case_preserves_task_prompt_and_initial_image(self):
        from worldaakit.benchmarks.stevo import STEVOI2V
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'alpha'
            path.mkdir()
            (path / 'alpha.yaml').write_text('id: alpha\nlevel: simple\nprompts:\n  video_WM: "A ball rolls."\n')
            (path / 'alpha_init_frame.png').write_bytes(b'image')
            case, = STEVOI2V({'data': tmp, 'repo': tmp}).cases(None)
            self.assertEqual(case.inputs['prompt'].data, 'A ball rolls.')
            self.assertEqual(Path(case.inputs['image'].uri), (path / 'alpha_init_frame.png').resolve())


class StevoRoleEvaluationTest(unittest.TestCase):
    def test_role_scores_three_independent_votes_and_saves_summary(self):
        from worldaakit.benchmarks.stevo import STEVOI2V

        class Judge:
            def __init__(self):
                self.seeds = []

            def invoke_many(self, batch, parameters):
                self.seeds.extend(p['seed'] for p in parameters)
                out = []
                for item in batch:
                    prompt = item['prompt']
                    if prompt == 'predict':
                        reply = 'Process: the object changes.'
                    elif prompt == 'state_evol':
                        reply = 'VERDICT: Yes'
                    else:
                        reply = json.dumps({prompt: prompt != 'artifact'})
                    out.append(SimpleNamespace(outputs={'text': Artifact('core.text', data=reply)}))
                return out

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / 'alpha'
            task.mkdir()
            (task / 'alpha.yaml').write_text(
                'id: alpha\nlevel: simple\nprompts:\n  video_WM: "A ball rolls."\n'
                'evaluation:\n  init2final_edit_prompt: edit\n'
            )
            (task / 'alpha_init_frame.png').write_bytes(b'image')
            video = root / 'video.mp4'
            video.write_bytes(b'video')
            bench = STEVOI2V({'data': str(root), 'repo': str(root)})
            case, = bench.cases(None)
            prediction = ArtifactBundle(case_id=case.id, outputs={'video': Artifact('core.video', uri=str(video))})
            judge = Judge()
            bench.judges = {'judge': judge}
            ctx = SimpleNamespace(run_dir=root / 'run')
            with (
                patch('worldaakit.benchmarks.stevo.upstream_functions', return_value=FUNCS),
                patch('worldaakit.benchmarks.stevo.upstream_statistics', return_value={'overall': {}}),
            ):
                case2 = replace(case, id='beta', metadata={**case.metadata, 'task_id': 'beta'})
                prediction2 = replace(prediction, case_id='beta')
                with patch('worldaakit.benchmarks.stevo.discover_tasks', return_value=[{}, {}]):
                    result = bench.evaluate((case, case2), (prediction, prediction2), ctx)
            self.assertEqual(result.metrics['paper_success_count'], 2)
            self.assertEqual(len(set(judge.seeds)), 32)
            self.assertTrue((ctx.run_dir / 'official/stevo-i2v/per_task/alpha/labels.json').is_file())


class PaperAggregationTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(callable(getattr(protocol, "aggregate_paper", None)), "paper aggregation is missing")

    def row(self, name, **votes):
        base = {k: [True, True, True] for k in protocol.LABELS}
        base['artifact'] = [False, False, False]
        base.update(votes)
        return {'task_id': name, 'votes': base,
                **{k: protocol.vote(v, protocol.VOTE_MODES[k]) for k, v in base.items()}}

    def test_paper_revotes_filters_and_preserves_raw(self):
        rows = [self.row('pass'), self.row('state_split', state_evol=[True, True, False]),
                self.row('coherence_split', coherence=[True, False, False]),
                self.row('no_control', occlusion_done=[False, False, True])]
        original = copy.deepcopy(rows)
        result = protocol.aggregate_paper(rows, available=221)
        m = result['metrics']
        self.assertEqual(m['scored_samples'], 4)
        self.assertEqual(m['controlled_samples'], 3)
        self.assertEqual(m['success_count'], 1)
        self.assertAlmostEqual(m['task_success_controlled_pct'], 100 / 3)
        self.assertEqual(m['joint_control_and_task_success_all_pct'], 25)
        self.assertAlmostEqual(m['state_progress_controlled_pct'], 200 / 3)
        self.assertAlmostEqual(m['coherence_controlled_pct'], 200 / 3)
        self.assertEqual(rows, original)
        self.assertFalse(result['leaderboard_comparable'])

    def test_live_aggregation_selects_paper_primary_and_keeps_public_comparison(self):
        result = protocol.aggregate([self.row("split", state_evol=[True, True, False])], available=221)
        self.assertEqual(result.get("primary_profile"), "paper-section-3.2-qwen-v1")
        self.assertEqual(result["primary_metrics"]["task_success_controlled_pct"], 0)
        self.assertEqual(result["metrics"]["task_success_all_pct"], 100)

    def test_no_controls_has_undefined_conditional_rate(self):
        row = self.row('hidden', occlusion_done=[False, False, False])
        m = protocol.aggregate_paper([row], available=221)['metrics']
        self.assertIsNone(m['task_success_controlled_pct'])
        self.assertEqual(m['joint_control_and_task_success_all_pct'], 0)

    def test_missing_or_incomplete_votes_rejected(self):
        for value in [None, [True], [True, True, 'true']]:
            row = self.row('bad')
            row['votes']['state_evol'] = value
            with self.assertRaises(ValueError):
                protocol.aggregate_paper([row], available=221)


class QwenVideoBodyTest(unittest.TestCase):
    def test_native_video_uses_file_uri_and_server_fps(self):
        body = qwen_video_body('model', 'prompt', Path('/tmp/video.mp4'), 'video')
        content = body['messages'][0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'prompt'})
        self.assertEqual(content[1]['video_url']['url'], Path('/tmp/video.mp4').resolve().as_uri())
        self.assertEqual(body['video_config']['fps'], 1.0)
        self.assertNotIn('temperature', body)

    def test_image_is_before_prompt_like_prior_reference_profile(self):
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix='.png') as f:
            Image.new('RGB', (1, 1)).save(f.name)
            body = qwen_video_body('model', 'prompt', Path(f.name), 'image')
        self.assertEqual([x['type'] for x in body['messages'][0]['content']], ['image_url', 'text'])

    def test_truncated_response_is_retried_and_preserved(self):
        from worldaakit.benchmarks._backends.stevo import QwenNativeVideo
        replies = [
            {'choices': [{'finish_reason': 'length', 'message': {'reasoning_content': 'partial'}}]},
            {'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': 'reason', 'content': 'answer'}}]},
        ]

        class Response:
            def __init__(self, value):
                self.value = value

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self):
                return json.dumps(self.value).encode()

        class Opener:
            def __init__(self):
                self.timeouts = []

            def open(self, request, timeout):
                self.timeouts.append(timeout)
                return Response(replies[len(self.timeouts) - 1])

        opener = Opener()
        model = QwenNativeVideo({'model': 'test'})
        messages = [{'role': 'user', 'content': [{'type': 'video', 'path': Path('/tmp/video.mp4')}, {'type': 'text', 'text': 'prompt'}]}]
        with patch('worldaakit.benchmarks._backends.stevo.qwen_judge.build_opener', return_value=opener):
            result = model.complete(messages, {}, SimpleNamespace())
        self.assertEqual(opener.timeouts, [1800, 1800])
        self.assertIn('answer', result.text)
        self.assertEqual(result.provenance['earlier_responses'], replies[:1])

    def test_service_model_identity_must_match_checkpoint(self):
        listing = {'data': [{'id': 'served', 'root': '/models/expected'}]}
        self.assertEqual(validate_model_listing(listing, 'served', '/models/expected')['id'], 'served')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            validate_model_listing(listing, 'served', '/models/other')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            validate_model_listing(listing, 'other', '/models/expected')
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            validate_model_listing({'data': [{'id': 'served'}]}, 'served', Path.cwd())

    def test_input_image_matches_prior_rgb_png_preprocessing(self):
        import base64
        import io
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'rgba.png'
            Image.new('RGBA', (2, 2), (20, 40, 60, 0)).save(source)
            body = qwen_video_body('model', 'prompt', source, 'image')
        url = body['messages'][0]['content'][0]['image_url']['url']
        self.assertTrue(url.startswith('data:image/png;base64,'))
        with Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))) as image:
            self.assertEqual(image.mode, 'RGB')
            self.assertEqual(image.getpixel((0, 0)), (20, 40, 60))


class StevoMatrixTest(unittest.TestCase):
    def test_case_camera_prompt_seed_and_scaled_intrinsics(self):
        import numpy as np
        from PIL import Image
        from worldaakit.benchmarks.stevo import STEVOCamera
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / 'data' / 'alpha'
            task.mkdir(parents=True)
            (task / 'alpha.yaml').write_text('id: alpha\nlevel: simple\nprompts:\n  camera_WM: ""\n  video_WM: "A ball rolls."\n')
            Image.new('RGB', (416, 240)).save(task / 'alpha_init_frame.png')
            actions = root / 'actions' / 'move'
            actions.mkdir(parents=True)
            np.save(actions / 'poses.npy', np.repeat(np.eye(4)[None], 253, axis=0))
            np.save(actions / 'intrinsics.npy', np.tile([400., 200., 300., 100.], (253, 1)))
            mapping = root / 'mapping.json'
            mapping.write_text(json.dumps({'alpha': {'camera': 'move', 'seed': 123}}))
            bench = STEVOCamera({'data': str(root / 'data'), 'camera_actions': str(root / 'actions'), 'camera_mapping': str(mapping)})
            case, = bench.cases(SimpleNamespace(work_dir=root / 'work'))
            self.assertEqual(case.inputs['prompt'].data, 'A ball rolls.')
            self.assertEqual(case.parameters, {'seed': 123})
            camera = case.inputs['camera'].data
            self.assertEqual(np.shape(camera['extrinsics_c2w']), (253, 4, 4))
            np.testing.assert_allclose(camera['intrinsics'][0], [200, 100, 150, 50])
            self.assertEqual(Registry.discover(strict=True).benchmark('stevo-camera').protocol, 'generation.camera_to_video')

    def test_video_prompt_can_be_selected_without_camera_judge(self):
        import numpy as np
        from PIL import Image
        from worldaakit.benchmarks.stevo import STEVOCamera
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = root / 'data' / 'alpha'
            task.mkdir(parents=True)
            (task / 'alpha.yaml').write_text('id: alpha\nlevel: simple\nprompts:\n  camera_WM: "Camera looks away."\n  video_WM: "The curtain closes, then opens."\n')
            Image.new('RGB', (832, 480)).save(task / 'alpha_init_frame.png')
            action = root / 'actions' / 'move'
            action.mkdir(parents=True)
            np.save(action / 'poses.npy', np.repeat(np.eye(4)[None], 253, axis=0))
            np.save(action / 'intrinsics.npy', np.tile([400., 200., 300., 100.], (253, 1)))
            mapping = root / 'mapping.json'
            mapping.write_text(json.dumps({'alpha': {'camera': 'move', 'seed': 123}}))
            bench = STEVOCamera({'data': str(root / 'data'), 'camera_actions': str(root / 'actions'),
                'camera_mapping': str(mapping), 'prompt_field': 'video_WM', 'camera_controlled': False})
            case, = bench.cases(None)
            self.assertEqual(case.inputs['prompt'].data, 'The curtain closes, then opens.')
            self.assertFalse(bench.option('camera_controlled'))
            moving = np.repeat(np.eye(4)[None], 253, axis=0)
            moving[:, 0, 3] = np.arange(253)
            np.save(action / 'poses.npy', moving)
            fixed = STEVOCamera({**bench.options, 'camera_motion': 'fixed'})
            fixed_case, = fixed.cases(None)
            np.testing.assert_allclose(fixed_case.inputs['camera'].data['extrinsics_c2w'],
                                       np.repeat(np.eye(4)[None], 253, axis=0))
            self.assertEqual(fixed_case.inputs['prompt'].data, case.inputs['prompt'].data)
            moving_case, = bench.cases(None)
            self.assertEqual(moving_case.inputs['camera'].data['extrinsics_c2w'][-1][0][3], 252)
            with self.assertRaisesRegex(ValueError, 'camera_motion'):
                list(STEVOCamera({**bench.options, 'camera_motion': 'invalid'}).cases(None))
            (task / 'alpha.yaml').write_text('id: alpha\nlevel: simple\nprompts:\n  camera_WM: ""\n  video_WM: "The curtain closes, then opens."\n')
            strict = STEVOCamera({**bench.options, 'prompt_field': 'camera_WM', 'fallback_prompt': False,
                                  'camera_controlled': True})
            empty_case, = strict.cases(None)
            self.assertEqual(empty_case.inputs['prompt'].data, '')
            default = STEVOCamera({**bench.options, 'prompt_field': 'camera_WM'})
            fallback_case, = default.cases(None)
            self.assertEqual(fallback_case.inputs['prompt'].data, 'The curtain closes, then opens.')

    def test_validate_three_block_camera(self):
        import numpy as np
        from worldaakit.models.matrix_game import validate_camera_npz
        with tempfile.TemporaryDirectory() as tmp:
            camera = Path(tmp) / 'camera.npz'
            np.savez(camera, extrinsics_c2w=np.repeat(np.eye(4)[None], 253, axis=0),
                     intrinsics=np.tile([400., 200., 300., 100.], (253, 1)))
            validate_camera_npz(camera, num_blocks=3)

    def test_native_three_blocks_use_historical_caption(self):
        import numpy as np
        from worldaakit.contracts import Request
        from worldaakit.models.matrix_game import MatrixGame3p5
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / 'runtime'
            runtime.mkdir()
            (runtime / 'infer.py').write_text('')
            image = root / 'image.png'
            image.write_bytes(b'image')
            camera = root / 'camera.npz'
            np.savez(camera, extrinsics_c2w=np.repeat(np.eye(4)[None], 253, axis=0),
                     intrinsics=np.tile([400., 200., 300., 100.], (253, 1)))

            class Context:
                work_dir = root / 'work'

                def command(self, argv, **kwargs):
                    self.argv = argv
                    path = Path(argv[argv.index('--output') + 1]) / 'first_person' / argv[argv.index('--name') + 1]
                    path.mkdir(parents=True)
                    (path / 'result.mp4').write_bytes(b'video')

            context = Context()
            model = MatrixGame3p5({'runtime_root': str(runtime), 'checkpoint': str(root / 'ckpt'),
                                  'wan_dir': str(root / 'wan'), 'da3_dir': str(root / 'da3'),
                                  'environment': '/env/bin/python'})
            model.start(context)
            request = Request(case_id='one', endpoint='camera', inputs={
                'image': Artifact.file('core.image', image), 'prompt': Artifact.value('core.text', 'ball rolls'),
                'camera': Artifact.value('control.camera_trajectory', {k: v.tolist() for k, v in np.load(camera).items()})},
                outputs=('video',), parameters={'seed': 123, 'num_blocks': 3, 'caption_mode': True})
            model.predict(request)
            argv = context.argv
            self.assertEqual(argv[argv.index('--num-blocks') + 1], '3')
            self.assertEqual(json.loads(Path(argv[argv.index('--caption') + 1]).read_text()),
                             {'detailed': {'0': {'start': '', 'dynamic': 'ball rolls'}}})
            self.assertNotIn('--prompt-file', argv)


class StevoInstallTest(unittest.TestCase):
    def test_camera_case_dependencies_are_in_install_extra(self):
        import re
        config = (Path(__file__).parents[2] / 'pyproject.toml').read_text()
        match = re.search(r'^stevo\s*=\s*\[(.*?)\]', config, re.M | re.S)
        self.assertIsNotNone(match, 'missing stevo optional dependency group')
        self.assertIn('numpy', match.group(1).lower())
        self.assertIn('pillow', match.group(1).lower())


if __name__ == '__main__':
    unittest.main()
