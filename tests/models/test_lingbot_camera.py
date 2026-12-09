"""CPU checks for camera adaptation, cache identity and native call mapping."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from worldaakit.contracts import Artifact, Request
from worldaakit.models import lingbot_world_v2 as worker
from worldaakit.models.lingbot_world_v2 import LingBotWorldV2CausalFast, camera_arrays
from worldaakit.models._shared.video_evidence import check_input_cache
from worldaakit._engine.planner import Planner, bind
from worldaakit.benchmarks.stevo import STEVOCamera, STEVOI2V
from worldaakit.registry import Registry


class LingBotCameraTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        image = self.root / 'image.png'
        Image.new('RGB', (416, 240)).save(image)
        self.request = Request(case_id='sample', endpoint='camera', inputs={
            'prompt': Artifact.value('core.text', 'A ball rolls behind a curtain.'),
            'image': Artifact.file('core.image', image),
            'camera': Artifact.value('control.camera_trajectory', {
                'extrinsics_c2w': np.repeat(np.eye(4)[None], 253, axis=0).tolist(),
                'intrinsics': np.tile([207.75, 207.75, 207.75, 119.75], (253, 1)).tolist(),
            })}, parameters={'frames': 253, 'fps': 16, 'seed': 42}, outputs=('video',))

    def test_both_protocols_bind_without_changing_static_route(self):
        self.assertEqual(bind(LingBotWorldV2CausalFast.spec(), STEVOI2V.spec()).endpoint, 'i2v')
        self.assertEqual(bind(LingBotWorldV2CausalFast.spec(), STEVOCamera.spec()).endpoint, 'camera')

    def test_fixed_camera_lengths_match_by_shape_for_local_and_wire_endpoints(self):
        registry = Registry.discover(strict=True)
        matrix = registry.model("matrix-game-3.5-base").spec()
        model = LingBotWorldV2CausalFast.spec()
        camera = model.endpoint("camera")
        wire = type(camera).from_value(camera.to_dict(), id="camera")
        for task in ("aeqa", "ar", "ignav", "manipulation"):
            bench = registry.benchmark(f"matrix-world-in-world-{task}").spec()
            self.assertTrue(Planner().plan(matrix, bench).runnable)
            for endpoint in (camera, wire):
                renamed = replace(model, id="third-party-camera", endpoints={"camera": endpoint})
                decision = Planner().plan(renamed, replace(bench, id="third-party-task"))
                self.assertEqual(decision.status, "not_applicable")
                self.assertIn("85 frames", decision.reasons[0])
                self.assertTrue(Planner().plan(renamed, STEVOCamera.spec()).runnable)

    def test_camera_contract_rejects_an_85_pose_request_before_inference(self):
        geometry = {k: v[:85] for k, v in self.request.inputs["camera"].data.items()}
        request = replace(self.request, parameters={"frames": 85}, inputs={**self.request.inputs,
                          "camera": Artifact.value("control.camera_trajectory", geometry)})
        with self.assertRaisesRegex(ValueError, "85 frames"):
            camera_arrays(request)

    def test_camera_scaling_and_invalid_frame_layout(self):
        poses, intrinsics = camera_arrays(self.request)
        self.assertEqual(poses.shape, (253, 4, 4))
        np.testing.assert_allclose(intrinsics[0], [415.5, 415.5, 415.5, 239.5])
        for frames in (112, 81, 125):
            # 125 aligns to chunks but mismatches this 253-pose input.
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                camera_arrays(replace(self.request, parameters={'frames': frames}))
        bad = dict(self.request.inputs['camera'].data)
        bad['intrinsics'] = [[float('nan'), 1, 1, 1]] * 253
        with self.assertRaises(ValueError):
            camera_arrays(replace(self.request, inputs={**self.request.inputs,
                'camera': Artifact.value('control.camera_trajectory', bad)}))

    def test_varying_intrinsics_are_rejected_instead_of_silently_ignored(self):
        camera = json.loads(json.dumps(self.request.inputs['camera'].data))
        camera['intrinsics'][-1][0] += 1
        with self.assertRaisesRegex(ValueError, 'constant intrinsics'):
            camera_arrays(replace(self.request, inputs={**self.request.inputs,
                'camera': Artifact.value('control.camera_trajectory', camera)}))

    def test_short_native_output_is_not_published(self):
        with self.assertRaisesRegex(ValueError, 'frame count'):
            self._native_export(True, wrong_frames=True)
        self.assertFalse((self.root / 'True' / 'vision.mp4').exists())

    def test_optional_camera_text_preserves_empty_historical_prompts(self):
        model = LingBotWorldV2CausalFast()
        model.source_evidence = {}
        inputs = {k: v for k, v in self.request.inputs.items() if k != 'prompt'}
        request = replace(self.request, inputs=inputs)
        row = model.sample(request)
        self.assertEqual(row['prompt'], '')
        evidence = model._artifact_bundle(request, self.root / "out.mp4", 0).provenance
        self.assertEqual(evidence["generation_inputs"]["prompt"], "")
        self.assertEqual(evidence["input_image_sha256"], evidence["generation_inputs"]["image_sha256"])
        self.assertIn("camera_sha256", evidence["generation_inputs"])
        inputs['prompt'] = Artifact.value('core.text', '')
        self.assertEqual(model.sample(replace(self.request, inputs=inputs))['prompt'], '')

    def test_camera_changes_invalidate_cache_with_same_case_and_seed(self):
        model = LingBotWorldV2CausalFast()
        model.source_evidence = {}
        first = model._generation_evidence(self.request)
        changed = json.loads(json.dumps(self.request.inputs['camera'].data))
        changed['extrinsics_c2w'][-1][0][3] = 0.5
        second = model._generation_evidence(replace(self.request, inputs={**self.request.inputs,
            'camera': Artifact.value('control.camera_trajectory', changed)}))
        check_input_cache(self.root, first, has_video=False)
        with self.assertRaisesRegex(ValueError, 'changed'):
            check_input_cache(self.root, second, has_video=True)

    def test_native_camera_and_static_export_regression(self):
        for camera in (False, True):
            with self.subTest(camera=camera):
                self._native_export(camera)

    def _native_export(self, camera, wrong_frames=False):
        request = self.request
        if not camera:
            request = replace(request, endpoint='i2v', inputs={k: v for k, v in request.inputs.items() if k != 'camera'},
                              parameters={'frames': 81, 'fps': 16, 'seed': 42})
        modules = {key: ModuleType(key) for key in (
            'torch', 'torch.distributed', 'wan', 'wan.configs', 'wan.distributed',
            'wan.distributed.util', 'wan.utils', 'wan.utils.utils')}
        modules['torch'].cuda = SimpleNamespace(set_device=lambda device: None)
        modules['torch'].distributed = modules['torch.distributed']
        dist = modules['torch.distributed']
        dist.init_process_group = lambda *args, **kwargs: None
        dist.broadcast_object_list = lambda *args, **kwargs: None
        dist.barrier = lambda *args, **kwargs: None
        modules['wan.configs'].WAN_CONFIGS = {'i2v-A14B': SimpleNamespace(sample_shift=10., sample_fps=16)}
        modules['wan.configs'].MAX_AREA_CONFIGS = {'480*832': 399360}
        modules['wan.distributed.util'].init_distributed_group = lambda: None
        calls = []
        def native_generate(prompt, image, **kwargs):
            path = Path(kwargs['action_path'])
            calls.append((prompt, kwargs, np.load(path / 'poses.npy'), np.load(path / 'intrinsics.npy')))
            return np.zeros((3, kwargs['frame_num'] - (16 if wrong_frames else 0), 2, 2), dtype=np.float32)
        modules['wan'].WanI2VCausal = lambda **kwargs: SimpleNamespace(generate=native_generate)
        modules['wan.utils.utils'].save_video = lambda frames, path, **kwargs: Path(path).write_bytes(b'raw')
        exports = []
        def transcode(argv, **kwargs):
            exports.append(argv)
            Path(argv[-1]).write_bytes(b'encoded')
        model = LingBotWorldV2CausalFast({'repo': str(self.root), 'checkpoint': str(self.root), 'ffmpeg': '/bin/ffmpeg'})
        model.context = SimpleNamespace(run_dir=self.root, rank=0)
        model.source_evidence = {}
        output = self.root / str(camera) / 'vision.mp4'
        output.parent.mkdir()
        with (patch.dict(sys.modules, modules),
              patch.dict('os.environ', {'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '8'}),
              patch.object(worker.subprocess, 'run', side_effect=transcode)):
            generate = model._load_generator(request)
            generate(request, output)
        prompt, args, poses, intrinsics = calls[0]
        self.assertEqual(prompt, request.inputs['prompt'].data)
        self.assertEqual(args['frame_num'], 253 if camera else 93)
        self.assertEqual((args['shift'], args['chunk_size'], args['seed']), (10, 4, 42))
        self.assertEqual(poses.shape[0], args['frame_num'])
        np.testing.assert_allclose(intrinsics[0], [415.5, 415.5, 415.5, 239.5])
        self.assertEqual(exports[0][exports[0].index('-frames:v') + 1], '253' if camera else '80')
        self.assertEqual(json.loads((output.parent / 'sample_args.json').read_text())['evaluation_frames'], 253 if camera else 80)
        provenance = model._artifact_bundle(request, output, 0).provenance
        self.assertEqual(provenance['camera_condition'], 'trajectory' if camera else 'static_identity')
        if camera:
            self.assertIn('camera_sha256', provenance['generation_inputs'])
