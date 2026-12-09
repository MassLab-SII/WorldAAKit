"""The runtime config of the Nano LIBERO release: the exported config with its legacy namespaces
and asset paths resolved. Weights and policy parameters are untouched."""
import hashlib
import json
from pathlib import Path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_config(source, checkpoint, vae, output):
    """Write the runtime config for ``checkpoint`` to ``output``, validated against the public
    config classes without building the model, and a receipt of every change next to it."""
    from omegaconf import DictConfig

    from cosmos_framework.inference.common.config import (
        deserialize_config_dict, structure_config, undo_config_replacements,
    )
    from cosmos_framework.utils.lazy_config.registry import locate

    original = json.loads(Path(source).read_text())
    # This export predates the internal cosmos3 -> vfm rename; the official loader maps vfm to the
    # public package, so compose that documented migration.
    text = (Path(source).read_text().replace("projects.cosmos3.cosmos3.", "projects.cosmos3.vfm.")
            .replace("projects/cosmos3/cosmos3/", "projects/cosmos3/vfm/"))
    config = json.loads(undo_config_replacements(text))
    model = config["model"]["config"]
    assert model["action_gen"] is True and model["max_action_dim"] == 64
    assert model["tokenizer"]["encode_exact_durations"] == [17, 61, 73]
    assert model["vlm_config"]["pretrained_weights"]["enabled"] is False
    model["tokenizer"].update(vae_path=str(vae), bucket_name="")
    model["vlm_config"]["tokenizer"].update(config_variant="hf", pretrained_model_name=str(checkpoint))
    # The audio tokenizer conversion is written into the derived checkpoint view; the Hub
    # snapshot stays as downloaded.
    model["sound_tokenizer"]["from_checkpoint"] = True
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2) + "\n")
    parsed = deserialize_config_dict(output)
    targets = []

    def visit(value, path=()):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("_target_", "_type"):
                    targets.append({"path": ".".join((*path, key)), "value": item, "resolved": locate(item) is not None})
                else:
                    visit(item, (*path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, (*path, str(index)))

    visit(parsed)
    structured = structure_config(parsed["model"], DictConfig)
    changes = []

    def diff(old, new, path=()):
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(set(old) | set(new)):
                diff(old.get(key), new.get(key), (*path, key))
        elif old != new:
            changes.append({"path": ".".join(path), "before": old, "after": new})

    diff(original, config)
    receipt = {"status": "cpu_config_validated", "source_config_sha256": _sha(source),
               "runtime_config_sha256": _sha(output), "target_checks": targets, "changes": changes,
               "architecture": type(structured).__name__, "gpu_model_load": False, "weights_modified": False}
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
