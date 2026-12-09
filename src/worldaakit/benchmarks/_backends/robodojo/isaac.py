"""Private Kit configuration and reusable worker caches for Isaac Sim 5.1."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def asset_mirror_config(manifest, attempt):
    """Record verified local bytes for the simulator's native URL aliases."""
    manifest = Path(manifest)
    records = json.loads(manifest.read_text())['files']
    aliases = []
    for name, item in records.items():
        path = (manifest.parent / name).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError('Isaac mirrored asset escapes its manifest directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Isaac mirrored asset hash mismatch: ' + name)
        aliases.append({'alias': item['url'], 'path': str(path)})
    config = Path(attempt) / 'isaac-asset-aliases.json'
    if any(c.isspace() for c in str(config)):
        raise ValueError('Isaac attempt path cannot contain whitespace')
    config.write_text(json.dumps({'app': {'client': {'aliases': aliases}}}, indent=2))
    return config


def isolated_kit(root, worker, attempt):
    root, attempt = Path(root), Path(attempt)
    if not root.is_absolute() or any(c.isspace() for c in str(root)):
        raise ValueError('Isaac isolation root must be absolute and contain no whitespace (IsaacLab kit_args uses split)')
    if any(c.isspace() for c in str(attempt)):
        raise ValueError('Isaac attempt path cannot contain whitespace')
    # Worker is an opaque identity, never interpreted as a path component.
    owner = hashlib.sha256(str(worker).encode()).hexdigest()[:24]
    cache = root / owner
    config = attempt.absolute() / 'isaac-runtime'
    config.mkdir(parents=True, exist_ok=True)
    for sub in ('portable', 'xdg', 'cuda', 'gl', 'warp'):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    user = config / 'user.config.json'
    if not user.exists():
        with user.open('x') as f:
            json.dump({}, f)
    arguments = ['--portable', '--portable-root', str(cache / 'portable'),
                 '--/app/userConfigPath=' + str(user),
                 '--/app/settings/loadUserConfig=false', '--/app/settings/persistent=false',
                 '--/log/file=' + str(config / 'kit.log'),
                 # A crash would otherwise stall 15+ minutes writing a breakpad dump nobody reads.
                 '--/crashreporter/enabled=false']
    environment = {'XDG_CACHE_HOME': str(cache / 'xdg'), 'CUDA_CACHE_PATH': str(cache / 'cuda'),
                   '__GL_SHADER_DISK_CACHE_PATH': str(cache / 'gl'), 'WARP_CACHE_PATH': str(cache / 'warp'),
                   'WORLDAAKIT_ISAAC_EXPECTED_ROOT': str(cache), 'WORLDAAKIT_ISAAC_RECEIPT': str(config / 'effective.json')}
    (config / 'requested.json').write_text(json.dumps({'schema': 1, 'worker': str(worker),
        'cache': str(cache), 'arguments': arguments, 'environment': environment}, indent=2))
    return arguments, environment


def python_paths(declared, root):
    """The runtime's declared ``{source:robodojo}`` import paths, inside the run view ``root``."""
    return [Path(path.replace("{source:robodojo}", str(root))) for path in declared]
