"""Opt-in passive startup/physics trace. Original actions and physics are unchanged."""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time


def serial(value):
    if hasattr(value, 'detach'):
        return serial(value.detach().cpu().tolist())
    if hasattr(value, 'tolist'):
        return serial(value.tolist())
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {'nonfinite': str(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def install():
    trace_root = os.environ.get('WORLDAAKIT_ROBODOJO_TRACE')
    receipt = os.environ.get('WORLDAAKIT_ISAAC_RECEIPT') or os.environ.get('WORLDAAKIT_ISAAC_ASSET_ALIASES')
    parent = Path(trace_root) if trace_root else Path(receipt).parent
    parent.mkdir(parents=True, exist_ok=True)
    # os.execv retains the PID; each launch still needs an immutable record.
    root = Path(tempfile.mkdtemp(prefix='process-' + str(os.getpid()) + '-', dir=parent))
    events = (root / 'events.jsonl').open('a', buffering=1)
    stacks = (root / 'python-stacks.log').open('a', buffering=1)
    faulthandler.enable(file=stacks, all_threads=True)
    # Keep fatal diagnostics, but do not asynchronously walk live Python frames.
    # Two simulator SIGSEGVs stopped halfway through the periodic stack dump.
    def event(phase, **fields):
        events.write(json.dumps({'at': time.time(), 'phase': phase, **serial(fields)}, allow_nan=False) + '\n')
    event('isaaclab_import_begin')
    from isaaclab.app import AppLauncher
    event('isaaclab_import_end')
    original_init = AppLauncher.__init__
    installed_aliases = []
    def launch(app, *args, **kwargs):
        event('app_launch_begin')
        original_init(app, *args, **kwargs)
        # Kit may install its own signal handlers during startup. Keep fatal
        # Python stacks in the persistent attempt directory for this diagnostic.
        faulthandler.enable(file=stacks, all_threads=True)
        import carb.settings
        import carb.tokens
        settings = carb.settings.get_settings()
        tokens = carb.tokens.get_tokens_interface()
        actual = {name: tokens.resolve('${' + name + '}') for name in ('data', 'cache', 'logs')}
        actual.update(user_config=settings.get('/app/userConfigPath'),
                      load_user_config=settings.get('/app/settings/loadUserConfig'),
                      save_user_config=settings.get('/app/settings/persistent'))
        event('app_ready', effective=actual)
        mirror = os.environ.get('WORLDAAKIT_ISAAC_ASSET_ALIASES')
        if mirror:
            import omni.client
            aliases = json.loads(Path(mirror).read_text())['app']['client']['aliases']
            for item in aliases:
                omni.client.set_alias(item['alias'], item['path'])
                installed_aliases.append(item['alias'])
            event('asset_aliases_applied', aliases=aliases)
        expected = os.environ.get('WORLDAAKIT_ISAAC_EXPECTED_ROOT')
        if expected:
            expected_path = Path(expected).resolve()
            for name in ('data', 'cache', 'logs'):
                if not Path(actual[name]).resolve().is_relative_to(expected_path):
                    raise RuntimeError('Kit did not honor isolated ' + name + ' path: ' + str(actual[name]))
            if actual['load_user_config'] is not False or actual['save_user_config'] is not False:
                raise RuntimeError('Kit persistent settings isolation was not applied')
            receipt = Path(os.environ['WORLDAAKIT_ISAAC_RECEIPT'])
            receipt.with_name('effective-' + root.name + '.json').write_text(json.dumps(actual, indent=2))
        if trace_root:
            install_physics(root, event)
    AppLauncher.__init__ = launch
    def cleanup():
        if installed_aliases:
            import omni.client
            for alias in reversed(installed_aliases):
                omni.client.set_alias(alias, None)
    return cleanup


def install_physics(root, event):
    import src.eval_client.eval_env as module
    from env.scene_manager.scene_manager import SceneManager
    original_reload = SceneManager.reload_env_scene
    def reload_scene(manager, env_id, *args, **kwargs):
        event('reload_env_begin', env=env_id)
        value = original_reload(manager, env_id, *args, **kwargs)
        event('reload_env_end', env=env_id)
        return value
    SceneManager.reload_env_scene = reload_scene
    original_create = module.create_eval_env
    def create(*args, **kwargs):
        event('environment_create_begin')
        from omegaconf import OmegaConf
        (root / 'environment-config.json').write_text(json.dumps(OmegaConf.to_container(args[0], resolve=True), indent=2))
        env = original_create(*args, **kwargs)
        event('environment_created', num_envs=env.num_envs, task=env.task_name)
        actions_file = (root / 'actions.jsonl').open('a', buffering=1)
        state_file = (root / 'states.jsonl').open('a', buffering=1)
        counters = {'action': 0, 'physics': 0}
        def snapshot(phase):
            row = {'at': time.time(), 'phase': phase, **counters, 'layouts': env.current_env_seed_map, 'robots': []}
            for robot, key in zip(env.robot_manager.robot_list, env.robot_manager.robot_key):
                data = key.data
                fields = {}
                for name in ('joint_pos', 'joint_vel', 'joint_acc', 'joint_pos_target', 'joint_vel_target',
                             'joint_pos_limits', 'joint_vel_limits', 'applied_torque', 'computed_torque', 'body_link_pose_w'):
                    try:
                        fields[name] = serial(getattr(data, name))
                    except AttributeError:
                        pass
                row['robots'].append({'arm': robot.arm_name, 'joint_names': key.joint_names,
                    'body_names': key.body_names, 'arm_indices': robot.arm_joint_indices,
                    'gripper_indices': robot.gripper_joint_indices, **fields})
            state_file.write(json.dumps(serial(row), allow_nan=False) + '\n')
        original_reset = env.reset
        def reset(*a, **kw):
            event('reset_begin', args=a, kwargs=kw)
            from .managed import rng_state
            (root / 'rng-before-reset.json').write_text(json.dumps(rng_state()))
            value = original_reset(*a, **kw)
            (root / 'rng-after-reset.json').write_text(json.dumps(rng_state()))
            import omni.usd
            from pxr import Usd, UsdGeom, UsdPhysics
            stage = omni.usd.get_context().get_stage()
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            bodies = {}
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    bodies[str(prim.GetPath())] = serial([list(row) for row in cache.GetLocalToWorldTransform(prim)])
            (root / 'initial-body-transforms.json').write_text(json.dumps(bodies))
            (root / 'robot-configs.json').write_text(json.dumps(serial([key.cfg.to_dict() for key in env.robot_manager.robot_key]), indent=2))
            from omni.physx import acquire_physx_interface
            scenes = {str(prim.GetPath()): {
                name: serial(prim.GetAttribute(name).Get()) for name in (
                    'physxScene:solverType', 'physxScene:enableExternalForcesEveryIteration',
                    'physxScene:enableGPUDynamics')}
                for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)}
            event('physics_configuration', gpu_override=acquire_physx_interface().get_overwrite_gpu_setting(),
                  simulation_config=env.sim_cfg.sim.to_dict(), usd_scenes=scenes)
            snapshot('reset_end')
            event('reset_end', layouts=env.current_env_seed_map)
            from worldaakit.harness.audit import checkpoint
            try:
                checkpoint('after_scene_reset')
            except RuntimeError:  # not running under an audited entry
                pass
            return value
        env.reset = reset
        original_action = env.take_action_batch
        def action(values, env_idx_list=None):
            counters['action'] += 1
            encoded = serial(values)
            row = {'at': time.time(), 'action_index': counters['action'], 'env_idx_list': env_idx_list,
                   'layouts': serial(env.current_env_seed_map), 'actions': encoded}
            row['actions_sha256'] = hashlib.sha256(json.dumps(encoded, sort_keys=True, allow_nan=False).encode()).hexdigest()
            actions_file.write(json.dumps(row, allow_nan=False) + '\n')
            snapshot('before_action')
            try:
                value = original_action(values, env_idx_list=env_idx_list)
            except BaseException as error:
                event('action_exception', error=repr(error), **counters)
                # Existing logs/last successful snapshot remain usable even if CUDA is poisoned.
                if os.environ.get('WORLDAAKIT_DIAGNOSTIC_STOP_FIRST_FAULT') and type(error).__name__ in ('PhysXBrokenError', 'PhysXFatalError'):
                    raise SystemExit(66) from error
                raise
            snapshot('after_action')
            if counters['action'] % 50 == 0:
                event('action_progress', **counters)
            return value
        env.take_action_batch = action
        original_control = env.robot_manager.control_robot
        def control(*a, **kw):
            value = original_control(*a, **kw)
            counters['physics'] += 1
            snapshot('targets_applied_before_physics')
            return value
        env.robot_manager.control_robot = control
        replay = os.environ.get('WORLDAAKIT_ROBODOJO_REPLAY')
        if replay:
            records = [json.loads(line) for line in Path(replay).read_text().splitlines()]
            def replay_batch():
                event('replay_begin', source=replay, records=len(records))
                env.model_client.call(func_name='reset')
                env.is_episode_end()
                for row in records:
                    if serial(env.current_env_seed_map) != row['layouts']:
                        raise ValueError('replay layout map differs from captured map')
                    data = row['actions']
                    digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
                    if digest != row['actions_sha256']:
                        raise ValueError('replay action record hash mismatch')
                    # Native Pi_05 deploy renders and collects observations before every action.
                    env.get_obs_batch(row['env_idx_list'])
                    env.take_action_batch(data, env_idx_list=row['env_idx_list'])
                    env.is_episode_end()
                event('replay_exhausted', records=len(records))
                raise SystemExit(67)  # A truncated trace can never become a scored episode.
            env.eval_one_episode_batch = replay_batch
        return env
    module.create_eval_env = create


@contextmanager
def execution_scope():
    """The simulator's audited-entry hook: Kit isolation receipts and physics traces when
    requested, and progress counting for managed batches, whose stall deadline needs it."""
    import os
    from .progress import progress
    cleanup = None
    if (os.environ.get("WORLDAAKIT_ISAAC_RECEIPT") or os.environ.get("WORLDAAKIT_ROBODOJO_TRACE")
            or os.environ.get("WORLDAAKIT_ISAAC_ASSET_ALIASES")):
        cleanup = install()
    try:
        with progress() if os.environ.get("WORLDAAKIT_ROBODOJO_PROGRESS") else nullcontext():
            yield
    except BaseException as error:
        from worldaakit.harness.audit import bound_failure_exit

        if any(name in sys.modules for name in (
            "simulation_app.simulation_app", "isaacsim.simulation_app.simulation_app",
        )):
            bound_failure_exit(error, preserve_at_shutdown=True)
        else:
            bound_failure_exit(error)
        raise
    finally:
        if cleanup:
            cleanup()
