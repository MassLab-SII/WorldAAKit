"""Episode-level recovery for RoboTwin 2.0: what identifies a task's native episodes, and
importing completed episodes from earlier frozen runs."""
import copy
import json
from pathlib import Path

from worldaakit.harness.episodes import EpisodeStore
from worldaakit.harness.recovery import keeps_sampling_state, source_identity
from worldaakit.io import digest_file, slugify

# Written next to each attempt's native results, so later runs can import its episodes.
IDENTITY_RECORD = "recovery-identity.json"


def identity(case, workspace, options, *, policy, contract, client):
    """The store identity of one task's episodes: the sealed split, the simulator, the client
    (``client``: root, driver and config paths), the policy (``policy``: the model that answers)
    and what it answers (``contract``: the bound action and its ``policy_rng``)."""
    overlay = options.get("curobo_overlay")
    rng = contract["policy_rng"]
    root, driver, config = client
    return {"schema": 2, "task": case.id, "task_config": case.metadata["task_config"],
            "total_episodes": case.metadata.get("total_episodes", case.metadata["episodes"]),
            "policy": policy, "action": contract["action"], "policy_rng": rng,
            "rng_sequence_start": case.metadata.get("episode_start", 0) if keeps_sampling_state(rng) else None,
            "simulator_source": source_identity(workspace),
            "client_source": source_identity(root),
            "client_driver_sha256": digest_file(Path(driver)),
            "client_config_sha256": digest_file(Path(config)),
            "simulator_runtime": options.get("environment"),
            "assets": str(Path(options["assets"]).resolve()),
            "curobo_build_sha256": digest_file(Path(overlay) / "build-manifest.json") if overlay else None}


def recovery_store(root, case, policy, contract, workspace, client, options):
    return EpisodeStore(root, identity(case, workspace, options, policy=policy, contract=contract, client=client))


def recorded_identity(attempt):
    """The identity an earlier attempt ran under, if it recorded one."""
    record = attempt / "native" / IDENTITY_RECORD
    return json.loads(record.read_text()) if record.is_file() else None


def split_episode(piece, index):
    rows = [row for row in piece["episodes"] if row["episode"] == index]
    if len(rows) != 1:
        raise ValueError("episode must occur exactly once")
    result = copy.deepcopy(piece)
    result.update(episode_start=index, num_episodes=1, episodes=rows, successes=int(rows[0]["success"]))
    return result


def import_previous(store, roots, case, validate):
    """Import only matching frozen runs, with both simulator and policy proof."""
    report = []
    for value in roots:
        root = Path(value).resolve()
        frozen = json.loads((root / "manifest.json").read_text())
        # The frozen code must still match its launch-time manifest.
        for name, checksum in frozen["release_files"].items():
            if digest_file(root / "release" / name) != checksum:
                raise ValueError(f"recovery source release changed: {root}")
        for native in root.glob(f"shards/*/runs/*/cells/*/tasks/{slugify(case.id)}/*/native"):
            attempt = native.parent
            if recorded_identity(attempt) != store.identity:
                report.append({"attempt": str(attempt), "status": "incompatible_protocol_or_checkpoint"})
                continue
            policy_audit = attempt / "policy_imports.json"
            if not policy_audit.is_file():
                continue
            pieces = sorted(native.glob("chunk-*.json"))
            if not pieces and (native / "result.json").is_file():
                pieces = [native / "result.json"]
            imported = 0
            for path in pieces:
                piece = json.loads(path.read_text())
                start = piece["episode_start"]
                audit = attempt / f"simulator_imports-{start:03d}.json"
                if not audit.is_file():
                    audit = attempt / "simulator_imports.json"
                if not audit.is_file():
                    continue
                for row in piece["episodes"]:
                    index = row["episode"]
                    payload = split_episode(piece, index)
                    validate(payload, index)
                    store.set_manifest(piece["sealed_manifest"])
                    store.save(index, payload, provenance=[("imports", audit), ("imports", policy_audit),
                                                           ("raw", path), ("run_manifest", root / "manifest.json")],
                               validate=lambda result, i=index: validate(result, i))
                    imported += 1
            report.append({"attempt": str(attempt), "status": "imported", "episodes": imported})
    return report
