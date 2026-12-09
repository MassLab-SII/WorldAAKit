"""Immutable, identity-bound native episode checkpoints for interrupted runs."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import random
from pathlib import Path
import uuid


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


class EpisodeStore:
    def __init__(self, root, identity):
        self.identity = identity
        self.key = digest(identity)
        self.root = Path(root) / self.key

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.root / "identity.json"
            if path.exists():
                if json.loads(path.read_text()) != self.identity:
                    raise ValueError("episode cache identity mismatch")
            else:
                atomic_json(path, self.identity)
            yield self

    def set_manifest(self, manifest):
        path = self.root / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError("sealed manifest changed during recovery")
        else:
            atomic_json(path, manifest)

    def manifest(self):
        path = self.root / "manifest.json"
        return json.loads(path.read_text()) if path.exists() else None

    def load(self, index, validate):
        path = self.root / f"episode-{index:05d}.json"
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        return self.validate_record(record, index, validate)

    def validate_record(self, record, index, validate):
        if record.get("identity") != self.key or record.get("payload_sha256") != digest(record["payload"]):
            raise ValueError(f"episode {index} checkpoint identity or digest mismatch")
        if record.get("migration"):
            raise ValueError(f"episode {index} was migrated by an unsupported older version")
        validate(record["payload"])
        for proof in record["provenance"]:
            source = Path(proof["path"])
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != proof["sha256"]:
                raise ValueError(f"episode {index} provenance changed: {source}")
        if not record["provenance"]:
            raise ValueError("episode checkpoint lacks provenance")
        return record

    def save(self, index, payload, *, provenance, validate):
        validate(payload)
        proofs = []
        for kind, source in provenance:
            source = Path(source).resolve()
            content = source.read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            snapshot = self.root / "proofs" / (checksum + ".json")
            snapshot.parent.mkdir(exist_ok=True)
            if not snapshot.exists():
                temporary = snapshot.with_suffix("." + uuid.uuid4().hex + ".tmp")
                temporary.write_bytes(content)
                temporary.replace(snapshot)
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != checksum:
                raise ValueError("episode provenance snapshot is corrupt")
            proofs.append({"kind": kind, "path": str(snapshot), "original_path": str(source),
                           "sha256": checksum})
        if not proofs:
            raise ValueError("episode checkpoint requires provenance")
        record = {"identity": self.key, "payload": payload, "payload_sha256": digest(payload),
                  "provenance": proofs}
        path = self.root / f"episode-{index:05d}.json"
        if path.exists():
            old = self.load(index, validate)
            if old["payload_sha256"] != record["payload_sha256"]:
                raise ValueError("refusing to overwrite a different completed episode")
            return old
        atomic_json(path, record)
        return record


def array_hash(array):
    """SHA-256 over the dtype name, the JSON shape list and the C-order bytes."""
    import numpy as np

    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str(a.dtype).encode() + json.dumps(list(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def capture_rng(cuda=False):
    """The process's Python, NumPy and torch RNG state (and CUDA's, with ``cuda``), JSON-ready."""
    import numpy as np
    import torch

    n = np.random.get_state()
    r = {
        "python": json.loads(json.dumps(random.getstate())),
        "numpy": [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])],
        "torch": torch.get_rng_state().tolist(),
    }
    if cuda:
        r["cuda"] = [x.tolist() for x in torch.cuda.get_rng_state_all()]
    return r


def restore_rng(r):
    """Restore a ``capture_rng`` state; raises if it does not round-trip exactly."""
    import numpy as np
    import torch

    def tuples(v):
        return tuple(tuples(x) for x in v) if isinstance(v, list) else v

    random.setstate(tuples(r["python"]))
    n = r["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(torch.tensor(r["torch"], dtype=torch.uint8))
    if "cuda" in r:
        torch.cuda.set_rng_state_all([torch.tensor(x, dtype=torch.uint8) for x in r["cuda"]])
    if capture_rng(cuda="cuda" in r) != r:
        raise ValueError("failed to restore the sealed native RNG state")
