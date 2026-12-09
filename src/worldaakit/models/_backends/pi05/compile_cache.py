"""Exclusive compiler caches, reusable across compatible policy restarts."""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import uuid


class CompileCache:
    def __init__(self, root, identity, namespace, private_root):
        self.identity = identity
        self.key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        slot = hashlib.sha256(str(namespace).encode()).hexdigest()[:24]
        shared = Path(root) / self.key / slot
        shared.mkdir(parents=True, exist_ok=True)
        self.lock = (shared / 'owner.lock').open('a+')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.path, self.shared = shared, True
        except BlockingIOError:
            self.lock.close()
            self.lock = None
            # Another evaluation owns the shared cache. Never wait on or modify it.
            self.path = Path(private_root) / ('private-' + uuid.uuid4().hex)
            self.shared = False
        for name in ('inductor', 'triton'):
            (self.path / name).mkdir(parents=True, exist_ok=True)

    @property
    def environment(self):
        return {'TORCHINDUCTOR_CACHE_DIR': str(self.path / 'inductor'),
                'TRITON_CACHE_DIR': str(self.path / 'triton')}

    @property
    def receipt(self):
        return {'key': self.key, 'path': str(self.path), 'exclusive_reusable_cache': self.shared,
                'identity': self.identity}

    def close(self):
        if self.lock is not None:
            self.lock.close()
            self.lock = None
