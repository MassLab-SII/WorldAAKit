import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from worldaakit._engine.planner import bind
from worldaakit.benchmarks.libero import Libero
from worldaakit.io import digest_file
from worldaakit.models._backends.cosmos3_policy.libero import policy
from worldaakit.models._backends.cosmos3_policy.libero.binding import (
    RELEASES,
    SETTINGS,
    SUPER_PARALLELISM,
    validate_binding,
)
from worldaakit.models.cosmos3_policy import (
    Cosmos3EdgeLibero,
    Cosmos3SuperLibero,
)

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
def test_completed_training_binding_and_independent_benchmark_pairing(tmp_path, model, release_id, registry):
    path, b = binding_fixture(tmp_path, release_id)
    assert validate_binding(path, release_id)[0] == b
    family = registry.model(model.id)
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
