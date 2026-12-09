import copy
import json
from pathlib import Path
import re
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.libero import Libero
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.contracts import Artifact, Request
from worldaakit.io import digest_file
from worldaakit.models import cosmos3_policy as policies
from worldaakit.models._backends.cosmos3_policy.libero import policy
from worldaakit.models._backends.cosmos3_policy.libero.binding import (
    RELEASES,
    SETTINGS,
    SUPER_PARALLELISM,
    validate_binding,
)
from worldaakit.models._backends.cosmos3_policy import codec
from worldaakit.models._backends.cosmos3_policy.fluxvla import model_config, release_configs
from worldaakit.models.cosmos3_policy import (
    Cosmos3EdgeLibero,
    Cosmos3SuperLibero,
)
from worldaakit.registry import Registry

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cosmos3_policy"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class Cosmos3PolicyBindingTests(unittest.TestCase):
    def test_each_architecture_binds_its_contract_and_backend_on_the_standard_benchmarks(self):
        registry = Registry.discover(strict=True)
        expected = {
            "cosmos3-edge-policy": {
                "libero": (policies.Cosmos3EdgeLibero, "per_call_seed"),
                "libero-unified": (policies.Cosmos3EdgeLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3EdgeRoboDojo, "torch_rng_v1"),
                "robotwin2": (policies.Cosmos3EdgeRoboTwin, "numpy_pcg64_v1")},
            "cosmos3-nano-policy": {
                "libero": (policies.Cosmos3NanoLibero, "per_call_seed"),
                "libero-unified": (policies.Cosmos3NanoLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3NanoRoboDojo, "torch_rng_v1"),
                "robotwin2": (policies.Cosmos3NanoRoboTwin, "torch_rng_v1")},
            "cosmos3-super-policy": {
                "libero": (policies.Cosmos3SuperLibero, "per_call_seed"),
                "libero-unified": (policies.Cosmos3SuperLibero, "per_call_seed"),
                "robodojo": (policies.Cosmos3SuperRoboDojo, "numpy_pcg64_v1"),
                "robotwin2": (policies.Cosmos3SuperRoboTwin, "numpy_pcg64_v1")}}
        protocols = {
            "libero": "robot.libero.osc_pose",
            "libero-unified": "robot.libero.osc_pose",
            "robodojo": "robot.robodojo.joint",
            "robotwin2": "robot.robotwin.joint",
        }
        for model, benchmarks in expected.items():
            family = registry.model(model)
            for benchmark, (implementation, rng) in benchmarks.items():
                with self.subTest(model=model, benchmark=benchmark):
                    binding = bind(family.spec(), registry.benchmark(benchmark).spec())
                    self.assertEqual(binding.protocol, protocols[benchmark])
                    self.assertIs(family.implementation_for(binding.protocol), implementation)
                    self.assertEqual(implementation.id, model)
                    self.assertEqual(family.spec().endpoint(binding.endpoint).constraints["policy_rng"], rng)
            # Every RoboDojo call answers each running environment.
            self.assertTrue(family.spec().endpoint("robot.robodojo.joint").constraints["batch"])
        with self.assertRaisesRegex(ValueError, "unknown option"):
            policies.Cosmos3NanoRoboDojo({"tokenizer": "/x"})

    def test_fluxvla_source_is_pinned_with_its_lazy_import_patch(self):
        (source,) = policies.Cosmos3NanoRoboTwin({"binding": "/b", "checkpoint": "/c"}).runtime_for_run().sources
        self.assertEqual((source["url"], source["revision"]),
                         ("https://github.com/FluxVLA/FluxVLA.git", "cd9206a0f7de7be7623a3a3617f706177468033d"))
        (patch,) = map(Path, source["patches"])
        text = patch.read_text()
        # The three registries import their optional policies only where those dependencies exist.
        self.assertEqual(re.findall(r"^\+\+\+ b/(\S+)", text, re.M), [
            "fluxvla/models/backbones/vlms/__init__.py", "fluxvla/models/heads/__init__.py",
            "fluxvla/models/vlas/__init__.py"])
        self.assertEqual(text.count("runtime_missing_names="), 3)

    def test_runtimes_follow_the_bound_backend(self):
        flux = policies.Cosmos3NanoRoboDojo({"binding": "/b", "checkpoint": "/c/model.pt", "flux_source": "/f",
                                             "statistics": "/s.json"}).runtime_for_run()
        self.assertEqual(flux.import_roots, {"fluxvla": "{flux_source}/fluxvla"})
        self.assertIn("{statistics}", flux.assets)
        self.assertEqual(flux.variables["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual((flux.sources, flux.python_paths), ((), ("{flux_source}",)))
        native = policies.Cosmos3SuperRoboTwin({"checksums": "/sums.json", "library_path": "/a:/b"}).runtime_for_run()
        self.assertEqual(native.import_roots, {"cosmos_framework": "{source:cosmos-framework}/cosmos_framework"})
        self.assertEqual([(s["url"], s["revision"], s["patches"]) for s in native.sources],
                         [("https://github.com/NVIDIA/cosmos-framework.git", "f44bc4775e748a7c61abc1c4a919c9449d1e5985", [])])
        local = policies.Cosmos3SuperRoboDojo({"framework_source": "/fw"}).runtime_for_run()
        self.assertEqual((local.sources, local.python_paths), ((), ("{framework_source}",)))
        self.assertEqual(local.import_roots, {"cosmos_framework": "{framework_source}/cosmos_framework"})
        self.assertIn("{checksums}", native.assets)
        self.assertEqual(native.variables["LD_LIBRARY_PATH"], "/a:/b")
        self.assertEqual((policies.Cosmos3EdgeRoboDojo.deterministic, policies.Cosmos3NanoRoboDojo.deterministic),
                         (True, False))
        self.assertEqual((policies.Cosmos3EdgeRoboTwin.domain, policies.Cosmos3SuperRoboTwin.domain,
                          policies.Cosmos3SuperRoboDojo.domain), (11, 21, 31))
        self.assertEqual((policies.Cosmos3EdgeRoboTwin.pair, policies.Cosmos3SuperRoboTwin.pair,
                          policies.Cosmos3SuperRoboDojo.pair), (False, True, True))


class Cosmos3CodecTests(unittest.TestCase):
    def test_joint_layout_matches_xpolicylab(self):
        recorded = json.loads((FIXTURES / "xpolicylab_joint_codec.json").read_text())
        packed = codec.pack_joints(recorded["state"])
        self.assertEqual(packed.dtype, np.float32)
        self.assertEqual(packed.tolist(), recorded["packed"])
        self.assertEqual(codec.plain(codec.unpack_joints(recorded["chunk"])), recorded["unpacked"])
        with self.assertRaises(ValueError):
            codec.unpack_joints(np.zeros((16, 14)))

    def test_seed_streams_continue_the_accepted_runs(self):
        # The accepted Super RoboTwin run (super-startup-r4-authority, lane session a7d48294) drew
        # 1826701614 for its first chunk from the lane's PCG64 stream seeded 0.
        self.assertEqual(codec.twin_seed(np.random.default_rng(0)), 1826701614)
        # RoboDojo draws with the native robolab bound 2**31.
        self.assertEqual(codec.dojo_seed(np.random.default_rng(0)), 1826701615)
        rng = np.random.default_rng(0)
        state = codec.pcg64_state(rng)
        first = [codec.twin_seed(rng) for _ in range(3)]
        codec.pcg64_state(rng, json.loads(json.dumps(state)))
        self.assertEqual([codec.twin_seed(rng) for _ in range(3)], first)
        with self.assertRaises(ValueError):
            codec.pcg64_state(rng, {"format": "torch_rng_v1"})

    def test_chunk_queue_executes_one_step_per_call_and_restarts_on_a_new_instruction(self):
        calls = []

        def generate(inputs):
            calls.append(inputs["prompt"])
            return np.arange(32 * 14, dtype=np.float32).reshape(32, 14) + len(calls)

        queue = codec.ChunkQueue(generate)
        request = {"joint_state": [0.] * 14, "prompt": "a",
                   **{name: np.zeros((4, 4, 3), np.uint8) for name in ("head_image", "left_wrist_image", "right_wrist_image")}}
        steps = [queue.step(request) for _ in range(33)]
        self.assertEqual(len(calls), 2)
        self.assertEqual(steps[1].tolist(), (np.arange(14, 28) + 1).tolist())
        queue.step({**request, "prompt": "b"})
        self.assertEqual(calls, ["a", "a", "b"])
        queue.reset()
        queue.step({**request, "prompt": "b"})
        self.assertEqual(len(calls), 4)
        with self.assertRaises(ValueError):
            queue.step({**request, "joint_state": [0.] * 13})


class Cosmos3ReleaseConfigTests(unittest.TestCase):
    def test_a_released_fluxvla_run_is_loaded_from_its_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            release = Path(directory)
            published = {
                "model": {"ori_action_dim": 14, "action_horizon": 32},
                "inference_model": {"pretrained_name_or_path": "./checkpoints/Cosmos3-Nano/transformer",
                                    "reinitialize_action_policy": True, "packed_attention_backend": "flash2",
                                    "vision_vae": {"pretrained_name_or_path": None},
                                    "vlm_backbone": {"vision_encoder_path": "./checkpoints/Cosmos3-Nano/vision_encoder",
                                                     "vlm_config": {"text_config": {"rms_norm_eps": "1e-06"}}}},
                "eval": {"eval_chunk_size": 32, "denormalize_action": {"norm_type": "quantile"},
                         "dataset": {"transforms": [{"type": "A"}, {"type": "B", "tokenizer": {"model_path": "./tok"}}]}}}
            (release / "config.json").write_text(json.dumps(published))
            config, evaluation = release_configs(release)
            config = model_config(config)
        self.assertEqual((config["pretrained_name_or_path"], config["vision_vae"]["pretrained_name_or_path"],
                          config["vlm_backbone"]["vision_encoder_path"], config["reinitialize_action_policy"]),
                         (None, None, None, False))
        self.assertEqual(config["packed_attention_backend"], "sdpa")
        self.assertEqual(config["vlm_backbone"]["vlm_config"]["text_config"]["rms_norm_eps"], 1e-06)
        self.assertEqual(evaluation["dataset"]["transforms"][1]["tokenizer"]["model_path"], str(release / "tokenizer"))
        self.assertEqual(published["inference_model"]["packed_attention_backend"], "flash2")  # the file is untouched


def image(root, name, value):
    path = root / f"{name}.png"
    Image.fromarray(np.full((6, 8, 3), value, np.uint8)).save(path)
    return Artifact.file("core.image", path)


def dojo_request(root, slots):
    state = {"left_arm_joint_state": [0.1] * 6, "left_ee_joint_state": [0.02],
             "right_arm_joint_state": [0.3] * 6, "right_ee_joint_state": [0.04], "left_ee_pose": [0.] * 7,
             "right_ee_pose": [0.] * 7}
    return Request("case", "robot.robodojo.joint", {
        **{camera: tuple(image(root, f"{camera}{i}", 10 * i + k) for i in range(len(slots)))
           for k, camera in enumerate(CAMERAS)},
        "state": Artifact.value("core.state", [state] * len(slots)),
        "instruction": Artifact.value("core.json", [f"task {slot}" for slot in slots]),
        "env_idx": Artifact.value("core.json", slots)}, ("joint_actions",))


class Cosmos3AdapterTests(unittest.TestCase):
    def test_fluxvla_robodojo_answers_a_chunk_per_environment_in_slot_order(self):
        seen = []

        class Policy:
            def act(self, observations):
                seen.extend(observations)
                return [np.full((32, 14), index, np.float32) for index, _ in enumerate(observations)]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3EdgeRoboDojo({"binding": str(root), "checkpoint": str(root / "model.pt")})
            model.policy = Policy()
            answer = model.predict(dojo_request(root, [4, 1]))
        self.assertEqual([obs["instruction"] for obs in seen], ["task 4", "task 1"])
        self.assertEqual(seen[1]["vision"]["cam_left_wrist"][0, 0].tolist(), [11] * 3)
        self.assertEqual(codec.pack_joints(seen[0]["state"]).tolist()[6], np.float32(0.02).item())
        chunks = answer.outputs["joint_actions"].data
        self.assertEqual((len(chunks), len(chunks[0])), (2, 32))
        self.assertEqual(chunks[1][0]["right_ee_joint_state"], [1.0])

    def test_super_robodojo_draws_one_native_seed_per_environment(self):
        calls = []

        def engine(observation, seed):
            calls.append((observation["prompt"], observation["head_image"][0, 0, 0], seed))
            return np.zeros((32, 14), np.float32)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3SuperRoboDojo({})
            model.engine, model.rng = engine, np.random.default_rng(0)
            answer = model.predict(dojo_request(root, [0, 7]))
            state = model.sampling_state()
        expected = np.random.default_rng(0)
        self.assertEqual(calls, [("task 0", 0, codec.dojo_seed(expected)), ("task 7", 10, codec.dojo_seed(expected))])
        self.assertEqual(answer.provenance["seeds"], [seed for *_, seed in calls])
        self.assertEqual(state["format"], "numpy_pcg64_v1")

    def test_native_robotwin_seeds_each_chunk_and_resets_between_episodes(self):
        seeds = []

        def engine(inputs, seed):
            seeds.append(seed)
            return np.ones((32, 14), np.float32) * len(seeds)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = policies.Cosmos3EdgeRoboTwin({})
            (root / "binding").mkdir()
            for name in ("native-config.yaml", "normalization.json"):
                (root / "binding" / name).write_text("{}")
            with patch("worldaakit.models._backends.cosmos3_policy.native.LocalEngine",
                       side_effect=lambda spec, path: engine), \
                    patch.object(policies.Cosmos3EdgeRoboTwin, "path", lambda self, name: root / name):
                model.start(SimpleNamespace(work_dir=root))
            self.assertEqual((model.identity["domain_id"], model.identity["ranks"]), (11, 1))
            request = Request("case", "robot.robotwin.joint", {
                **{name: image(root, name, 3) for name in ("head_image", "left_wrist_image", "right_wrist_image")},
                "joint_state": Artifact.value("core.state", [0.] * 14),
                "endpose": Artifact.value("core.state", {}), "prompt": Artifact.value("core.text", "go")}, ("joint_action",))
            first = [model.predict(request).outputs["joint_action"].data for _ in range(33)]
            model.reset("episode-1")
            model.predict(request)
        rng = np.random.default_rng(0)
        self.assertEqual(seeds, [codec.twin_seed(rng) for _ in range(3)])
        self.assertEqual((first[0], first[32]), ([1.0] * 14, [2.0] * 14))


    def test_an_unusable_gpu_reports_torchs_reason(self):
        from worldaakit.models._backends.cosmos3_policy.native import LocalEngine

        def init():
            raise RuntimeError("The NVIDIA driver on your system is too old (found version 12080)")

        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False, init=init))
        with patch.dict("sys.modules", {"torch": torch}), self.assertRaisesRegex(RuntimeError, "driver .* too old"):
            LocalEngine({}, Path("unused"))


class RoboDojoLaneTests(unittest.TestCase):
    def test_a_lane_gpu_places_its_policy_and_simulator(self):
        colocated = RoboDojo({"gpu": "3", "colocate_policy_simulator": True, "policy_gpu": 0, "simulator_gpu": 0})
        self.assertEqual((colocated.options["policy_gpu"], colocated.options["simulator_gpu"]), ("3", "3"))
        self.assertEqual(colocated.model_gpu(), "3")
        apart = RoboDojo({"gpu": "1", "simulator_gpu_offset": 4})
        self.assertEqual((apart.options["policy_gpu"], apart.options["simulator_gpu"]), ("1", "5"))
        # Without colocation or an offset every lane keeps the explicit devices.
        fixed = RoboDojo({"gpu": "2", "policy_gpu": 0, "simulator_gpu": 1})
        self.assertEqual((fixed.options["policy_gpu"], fixed.options["simulator_gpu"]), (0, 1))
        for bad in ({"gpu": "1", "simulator_gpu_offset": 0}, {"gpu": "1", "simulator_gpu_offset": 2,
                                                              "colocate_policy_simulator": True}):
            with self.assertRaises(ValueError):
                RoboDojo(bad)
        # The benchmark that holds the lanes keeps its own options; each lane copy derives its devices.
        lanes = [{"gpu": "0", "model": {"gpus": "0"}}, {"gpu": "1", "model": {"gpus": "1"}}]
        parent = RoboDojo({"lanes": lanes, "colocate_policy_simulator": True, "policy_gpu": 0, "simulator_gpu": 0})
        self.assertEqual(parent.options["policy_gpu"], 0)


# --- Self-trained Cosmos3 LIBERO policies ---

EDGE_RELEASE = "cosmos3-edge-selftrained-liberoall-iter5000-ema"
SUPER_RELEASE = "cosmos3-super-selftrained-liberoall-iter5000-ema"
MODELS = ((Cosmos3EdgeLibero, EDGE_RELEASE), (Cosmos3SuperLibero, SUPER_RELEASE))


def asset(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return {"path": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
            "sha256": digest_file(path)}


def binding_fixture(root, release_id):
    release = RELEASES[release_id]
    checkpoint = root / "iter_000005000"
    metadata = asset(checkpoint / "model/.metadata", "checkpoint metadata")
    receipt = asset(root / "checkpoint-receipt.json", {
        "status": "verified", "revision": release.revision, "iteration": 5000, "weights": "net_ema",
        "files": [{**metadata, "path": "model/.metadata", "verified": True}],
    })
    view = root / "checkpoint-view"
    (view / "model").mkdir(parents=True)
    (view / "model/.metadata").symlink_to(metadata["path"])
    source = root / "framework"
    native = asset(source / "cosmos_framework/scripts/action_policy_server_libero.py", "# policy fixture\n")
    manifest = asset(root / "framework-manifest.json", {
        "revision": release.framework,
        "files": [{"path": "cosmos_framework/scripts/action_policy_server_libero.py", "sha256": native["sha256"]}],
    })
    overlay = root / "attention"
    flash = asset(overlay / "flash_attn_3_nv.py", "# attention fixture\n")
    auxiliary = asset(root / "tokenizer.json", {})
    exits = []
    for rank in range(release.training_nodes):
        value = {"rc": 0, **({"node_rank": rank} if release.training_nodes > 1 else {})}
        exits.append({**asset(root / f"exit-{rank}.json", value), "value": value})
    b = {
        "model_id": release_id, "model_revision": release.revision, "framework_revision": release.framework,
        "protocol": SETTINGS, "weights": "net_ema", "checkpoint_iteration": 5000,
        "framework_source": str(source), "framework_manifest": manifest,
        "checkpoint_original": str(checkpoint), "checkpoint_view": str(view), "checkpoint_receipt": receipt,
        "view_links": [{"link": "model/.metadata", "target": metadata["path"]}],
        "runtime_config": asset(root / "config.yaml", "model: fixture\n"),
        "config_changes": asset(root / "config-changes.json", {}),
        "normalization": asset(root / "normalization.json", {}), "vae": asset(root / "vae.pth", "vae"),
        "auxiliary_assets": asset(root / "auxiliary-assets.json", {"files": [auxiliary]}),
        "attention": {**asset(root / "attention.json", {
            "status": "prepared", "backend": "flash3", "version": "1.0.3+cu128.torch210", "root": str(overlay),
            "files": [{"path": "flash_attn_3_nv.py", "sha256": flash["sha256"]}],
        }), "root": str(overlay)},
        "training_completion": {"status": "verified", "job": release.revision.split(":")[0], "exits": exits},
    }
    if release.world_size > 1:
        b.update(parallelism=SUPER_PARALLELISM, loading_optimization={
            "version": "buffered-parallel-ema-read-v1", "changes_inference_or_seed": False,
            "source_manifest": manifest["path"],
        })
    path = root / "binding.json"
    path.write_text(json.dumps(b))
    return path, b


@pytest.mark.parametrize("model,release_id", MODELS)
def test_completed_training_binding_and_independent_benchmark_pairing(tmp_path, model, release_id):
    path, b = binding_fixture(tmp_path, release_id)
    assert validate_binding(path, release_id)[0] == b
    family = Registry.discover(strict=True).model(model.id)
    binding = bind(family.spec(), Libero.spec())
    assert binding.endpoint == "robot.libero.osc_pose"
    assert family.implementation_for(binding.protocol) is model


@pytest.mark.parametrize("model,release_id", MODELS)
@pytest.mark.parametrize("corruption", ["weights", "iteration", "job", "exit", "exit_value", "auxiliary", "receipt", "source"])
def test_selftrained_binding_rejects_wrong_or_changed_assets(tmp_path, model, release_id, corruption):
    path, b = binding_fixture(tmp_path, release_id)
    if corruption == "weights":
        b["weights"] = "net"
    elif corruption == "iteration":
        b["checkpoint_iteration"] = 2800
    elif corruption == "job":
        b["training_completion"]["job"] = "unfinished-job"
    elif corruption == "exit":
        b["training_completion"]["exits"] = []
    elif corruption == "exit_value":
        # Even a zero return code recorded in the binding cannot replace the original exit file.
        row = b["training_completion"]["exits"][0]
        row.update(asset(Path(row["path"]), {**row["value"], "rc": 1}))
    elif corruption == "auxiliary":
        (tmp_path / "tokenizer.json").write_text("changed")
    elif corruption == "receipt":
        row = b["checkpoint_receipt"]
        value = json.loads(Path(row["path"]).read_text())
        b["checkpoint_receipt"] = asset(Path(row["path"]), {**value, "weights": "net"})
    else:
        (Path(b["framework_source"]) / "cosmos_framework/scripts/action_policy_server_libero.py").write_text("changed")
    path.write_text(json.dumps(b))
    with pytest.raises(AssertionError):
        validate_binding(path, release_id)


def test_super_requires_distinct_successful_training_nodes_and_bound_loader(tmp_path):
    path, original = binding_fixture(tmp_path, SUPER_RELEASE)
    for change in ("duplicate_rank", "parallelism", "loader", "manifest"):
        b = copy.deepcopy(original)
        if change == "duplicate_rank":
            b["training_completion"]["exits"][1] = b["training_completion"]["exits"][0]
        elif change == "parallelism":
            b["parallelism"]["cp_size"] = 1
        elif change == "loader":
            b["loading_optimization"]["changes_inference_or_seed"] = True
        else:
            b["loading_optimization"]["source_manifest"] = str(tmp_path / "another-manifest.json")
        path.write_text(json.dumps(b))
        with pytest.raises(AssertionError):
            validate_binding(path, SUPER_RELEASE)


@pytest.mark.parametrize("model,release_id", MODELS)
def test_model_rejects_wrong_source_or_rank_count_before_loading(tmp_path, model, release_id):
    path, b = binding_fixture(tmp_path, release_id)
    options = {"binding": str(path), "framework_source": b["framework_source"]}
    context = SimpleNamespace(work_dir=tmp_path, rank=0, world_size=RELEASES[release_id].world_size)
    with patch.object(policy, "Policy") as loader:
        with pytest.raises(ValueError, match="framework_source"):
            model({**options, "framework_source": str(tmp_path)}).start(context)
        context.world_size += 1
        with pytest.raises(ValueError, match="model rank"):
            model(options).start(context)
        loader.assert_not_called()


def direct_receipt():
    return {"status": "passed", "source_prefix": "net_ema.", "tensors": 1425, "elements": 64019071168,
            "verification_method": "ema_single_read_final_local_values_sha256_v1", "missing": [], "unused": [],
            "read_seconds": 2.0, "verify_seconds": 1.0, "total_seconds": 3.0}


@pytest.mark.parametrize("change", [None, {"elements": 1}, {"source_prefix": "net."}, {"unused": ["weight"]},
                                   {"verification_method": "keys_only"}])
def test_direct_loader_requires_complete_ema_value_verification(change):
    loaded = {**direct_receipt(), **(change or {})}
    if change:
        with pytest.raises(AssertionError):
            policy.verify_direct_ema(loaded)
    else:
        assert policy.verify_direct_ema(loaded) == direct_receipt()
    with pytest.raises(AssertionError, match="receipt missing"):
        policy.verify_direct_ema(None)


class TwoRanks:
    get_rank = staticmethod(lambda: 0)
    get_world_size = staticmethod(lambda: 2)
    barrier = staticmethod(lambda: None)

    @staticmethod
    def all_gather_object(rows, value):
        rows[:] = [value, {**value, "rank": 1}]


@pytest.mark.parametrize("behavior", ["missing", "duplicate", "different_net", "failed"])
def test_super_only_accepts_the_served_net_receipt_and_restores_loader(behavior):
    loader = ModuleType("cosmos_framework.inference.verified_ema")
    original = loader.load_verified_ema = lambda *args: direct_receipt()
    inference = ModuleType("cosmos_framework.inference")
    inference.verified_ema = loader
    net = object()

    def service(args):
        if behavior == "failed":
            raise RuntimeError("load failed")
        if behavior != "missing":
            loader.load_verified_ema(object() if behavior == "different_net" else net)
        if behavior == "duplicate":
            loader.load_verified_ema(net)
        return SimpleNamespace(model=SimpleNamespace(net=net))

    with patch.dict(sys.modules, {"cosmos_framework.inference": inference}), \
            pytest.raises(RuntimeError if behavior == "failed" else AssertionError):
        policy.load_super_service(SimpleNamespace(ActionModelService=service), None)
    assert loader.load_verified_ema is original


def test_super_identity_is_stable_across_load_times_but_retains_full_evidence(tmp_path):
    loaded = direct_receipt()
    policy.distributed_load_receipt(loaded, tmp_path, TwoRanks)
    original = digest_file(tmp_path / "model-load-verification.json")
    loaded.update(read_seconds=8.0, verify_seconds=2.0, total_seconds=10.0)
    policy.distributed_load_receipt(loaded, tmp_path, TwoRanks)
    assert digest_file(tmp_path / "model-load-verification.json") == original
    assert json.loads((tmp_path / "rank0-model-load-verification.json").read_text())["total_seconds"] == 10.0
    assert len(json.loads((tmp_path / "model-load-verification.json").read_text())["ranks"]) == 2


@pytest.mark.parametrize("model,release_id", MODELS)
def test_policy_selects_the_correct_native_loader(tmp_path, model, release_id):
    path, b = binding_fixture(tmp_path, release_id)
    distributed = RELEASES[release_id].world_size > 1
    seen = {}
    native = ModuleType("cosmos_framework.scripts.action_policy_server_libero")
    native.__file__ = str(Path(b["framework_source"]) / "cosmos_framework/scripts/action_policy_server_libero.py")

    class Args:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def build_setup_overrides(self):
            return SimpleNamespace()

    def service(args):
        seen["args"] = args
        seen["setup"] = args.build_setup_overrides()
        net = SimpleNamespace()
        if distributed:
            loader.load_verified_ema(net, args.checkpoint.checkpoint_path)
        return SimpleNamespace(format_prompt_as_json=True, action_normalization="quantile_rot",
                               setup_args=seen["setup"], model=SimpleNamespace(net=net))

    native.ActionServerArgs, native.ActionModelService = Args, service
    torch = ModuleType("torch")
    torch.set_num_threads = lambda _: None
    torch.cuda = SimpleNamespace(set_device=lambda device: seen.update(device=device))
    torch.distributed = TwoRanks
    flash = ModuleType("flash_attn_3_nv")
    flash.__file__ = str(Path(b["attention"]["root"]) / "flash_attn_3_nv.py")
    scripts = ModuleType("cosmos_framework.scripts")
    scripts.action_policy_server_libero = native
    args_module = ModuleType("cosmos_framework.inference.common.args")
    args_module.CheckpointOverrides = lambda **kwargs: SimpleNamespace(**kwargs)
    inference = ModuleType("cosmos_framework.inference")
    loader = ModuleType("cosmos_framework.inference.verified_ema")
    original_load = loader.load_verified_ema = lambda *args: direct_receipt()
    inference.verified_ema = loader
    modules = {"torch": torch, "torch.distributed": TwoRanks, "flash_attn_3_nv": flash,
               "cosmos_framework.scripts": scripts, "cosmos_framework.inference.common.args": args_module,
               "cosmos_framework.inference": inference}
    versions = {"torch": "2.10.0+cu128", "transformers": "4.57.6", "flash-attn-3-nv": "1.0.3+cu128.torch210"}
    with patch.dict(sys.modules, modules), patch.dict("os.environ", {"I4_ATTN_BACKENDS": "flash3", "LOCAL_RANK": "0"}), \
            patch("importlib.metadata.version", versions.__getitem__), patch.object(policy, "load_ema_into_net") as ema, \
            patch.object(policy, "verify_dcp", return_value={"status": "passed"}) as verify:
        result = policy.Policy(release_id, path, tmp_path / "evidence")
    assert result.identity["model_revision"] == b["model_revision"]
    assert seen["args"].seed == 0 and seen["args"].action_chunk_size == 16
    assert not seen["setup"].use_torch_compile and not seen["setup"].use_cuda_graphs
    if distributed:
        ema.assert_not_called()
        verify.assert_not_called()
        assert seen["setup"].cp_size == 2 and seen["setup"].dp_shard_size == 2 and seen["device"] == 0
        assert model.runtime.launcher == "torchrun" and model.runtime.gpus_per_replica == 2
        assert loader.load_verified_ema is original_load
    else:
        ema.assert_called_once()
        verify.assert_called_once()


if __name__ == "__main__":
    unittest.main()
