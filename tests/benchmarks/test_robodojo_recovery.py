from contextlib import redirect_stderr
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from worldaakit.harness import supervision
from worldaakit.harness.episodes import EpisodeStore, atomic_json
from worldaakit.benchmarks._backends.robodojo import channel, known_issues
from worldaakit.benchmarks._backends.robodojo.diagnostics import execution_scope
from worldaakit.benchmarks._backends.robodojo.recovery import Lane, make_store, run_managed
from worldaakit.benchmarks._backends.robodojo.results import (
    SIMULATOR_POLICY, account_task, accounted_rows, aggregate_robodojo, crash_evidence, failure_statistics)
from worldaakit.benchmarks.robodojo import CKPT_NAME, RoboDojo, RoboDojoRoboProbe
from worldaakit._engine.runtime import CommandFailed, RuntimeExecutor
from worldaakit.contracts import Artifact, ArtifactBundle, RuntimeSpec
from worldaakit.benchmarks._backends.robodojo.managed import ManagedRoboDojo


class RoboDojoRecoveryTest(unittest.TestCase):
    def test_material_manifest_changes_do_not_reuse_a_sealed_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layout = root / 'assets/Eval_Layout/RoboDojo/arx_x5/0/stack_bowls_0.json'
            layout.parent.mkdir(parents=True)
            layout.write_text('{}')
            manifest = root / 'mirror.json'
            options = {'assets': str(root / 'assets'), 'isaac_asset_mirror': str(manifest)}
            case = SimpleNamespace(id='stack_bowls', metadata=RoboDojo({'episodes': 1}).task_definitions()['stack_bowls'])
            lane = SimpleNamespace(rng='per_call_seed', identity={'model': 'fixed'}, name='WorldAAKit_Channel')
            with patch('worldaakit.benchmarks._backends.robodojo.recovery.source_identity', return_value={'source': 'pin'}):
                manifest.write_text('{"files": {"material": {"sha256": "first"}}}')
                first = make_store(root / 'cache', case, lane, root / 'work', options, False)
                manifest.write_text('{"files": {"material": {"sha256": "changed"}}}')
                second = make_store(root / 'cache', case, lane, root / 'work', options, False)
            self.assertNotEqual(first.key, second.key)

    def test_sealed_shutdown_does_not_hang_or_accept_an_unsealed_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / 'boundary.json'
            helper = ManagedRoboDojo(receipt)
            with self.assertRaises(RuntimeError):
                helper.shutdown(lambda: None, lambda: None, .1)
            receipt.write_text('{}')
            receipt.with_name('boundary-imports.json').write_text('{}')
            code = ('from worldaakit.benchmarks._backends.robodojo.managed import ManagedRoboDojo; import time; '
                    f'ManagedRoboDojo({str(receipt)!r}).shutdown(lambda: None, lambda: time.sleep(20), .1)')
            completed = subprocess.run([sys.executable, '-c', code], env={**os.environ,
                'PYTHONPATH': str(Path(__file__).parents[2] / 'src')}, timeout=3)
            self.assertEqual(completed.returncode, 0)
            self.assertEqual(json.loads(receipt.with_name('shutdown.json').read_text())['status'], 'forced_after_seal')

    def test_native_queue_preserves_consumed_unstable_layouts(self):
        manager = SimpleNamespace(seed_info=dict.fromkeys(range(4)), seed_list=[1, 2, 3], idx=0)
        env = SimpleNamespace(seed_manager=manager, unstable_nums=0)
        resume = {'unstable_nums': 1, 'worldaakit_boundary': {'schema': 1, 'seed_list': [0, 1, 2, 3],
                                                          'seed_index': 2, 'rng': {'native': 'state'}}}
        with patch('worldaakit.benchmarks._backends.robodojo.managed.rng_state') as restore:
            ManagedRoboDojo('/unused').restore(env, resume)
            restore.assert_called_once_with({'native': 'state'})
        self.assertEqual(manager.seed_list[manager.idx:], [2, 3])
        self.assertEqual(env.unstable_nums, 1)

    def test_native_replacement_preserves_environment_slot_assignment(self):
        env = SimpleNamespace(num_envs=4, seed_manager=SimpleNamespace(get_seeds=lambda **_: self.fail("must retain pending slots")))
        resume = {"worldaakit_boundary": {"pending_seeds": [0, 4, 2, 3]}}
        self.assertEqual(ManagedRoboDojo('/unused').next_seeds(env, resume, 4), [0, 4, 2, 3])

    def test_failed_batch_rolls_back_queue_and_restores_the_policy_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # abnormal_episodes=raise: one attempt per batch and a failing task, as before batches were
            # supervised (the default now gives a batch two attempts; test_robodojo_supervision).
            benchmark = RoboDojo({'episodes': 4, 'batch_cache_dir': str(root / 'cache'), 'batch_attempts': 1,
                                  'isaac_isolation_root': str(root / 'isaac-cache'), 'abnormal_episodes': 'raise'})
            case = SimpleNamespace(id='stack_bowls', metadata=benchmark.task_definitions()['stack_bowls'])
            store = EpisodeStore(root / 'cache', {'protocol': 'fixed'})
            run_id = 'worldaakit-' + store.key[:16]
            rng = {'format': 'jax_rng_v1', 'counter': 0}
            calls, restores = [], []
            private_runs = []
            fail = True

            def snapshot():
                return copy.deepcopy(rng)

            def restore(state):
                rng.update(state)
                restores.append(copy.deepcopy(state))

            policy = {'id': 'pi05-robodojo-sim10', 'version': 'v', 'options': {}, 'content': {'weights': 'w'}}
            lane = Lane(name='WorldAAKit_Channel', rng='jax_rng_v1', identity=policy, record={'policy': policy},
                        snapshot=snapshot, restore=restore, hooks=(execution_scope, channel.client))

            def command(arguments, **kwargs):
                private_runs.append((arguments, kwargs['environment']))
                boundary = Path(kwargs['environment']['WORLDAAKIT_ROBODOJO_BOUNDARY'])
                resume_path = store.root / 'native-data' / f'_resume_{run_id}.json'
                old = json.loads(resume_path.read_text()) if resume_path.exists() else None
                count = old['success_nums'] + old['fail_nums'] if old else 0
                if old:
                    self.assertEqual(old['abandoned_layout_ids'], [])
                calls.append(count)
                rng['counter'] += 10
                if count == 2 and fail:
                    # The validated prefix CUDA 700 accounting may score (account_execution_failure).
                    prefix = json.loads((attempt / 'native-prefix.json').read_text())
                    self.assertEqual(len(prefix['rows']), 2)
                    self.assertEqual(len(prefix['batch_records']), 1)
                    atomic_json(resume_path, {**old, 'abandoned_layout_ids': [2]})
                    raise CommandFailed('GPU context failed during the next batch')
                count += 2
                details = {str(i): {'layout_id': i, 'success': bool(i % 2), 'score': float(i % 2)} for i in range(count)}
                result = {'details': details, 'eval_time': count, 'score': 50., 'success_rate': .5}
                resume = {'run_id': run_id, 'task_name': case.id, 'eval_seed': 0, 'details': details,
                          'success_nums': count // 2, 'fail_nums': count // 2, 'total_score': count / 2,
                          'unstable_nums': 0, 'abandoned_layout_ids': [],
                          'worldaakit_boundary': {'schema': 1, 'seed_list': list(range(4)), 'seed_index': count, 'rng': {}}}
                result_path = store.root / 'native-data' / run_id / '_result.json'
                result_path.parent.mkdir(exist_ok=True)
                atomic_json(result_path, result)
                atomic_json(resume_path, resume)
                atomic_json(boundary.with_name('boundary-imports.json'), {})
                atomic_json(boundary, {'schema': 1, 'run_id': run_id, 'resume': resume, 'result': result,
                                       'complete': count == 4, 'result_path': str(result_path)})

            with patch('worldaakit.benchmarks._backends.robodojo.recovery.make_store', return_value=store):
                attempt = root / 'attempt1'
                attempt.mkdir()
                with self.assertRaises(CommandFailed):
                    run_managed(benchmark, case, lane, root, attempt, SimpleNamespace(command=command), 100, {}, ['native.py', '--kit_args=--enable isaacsim.sensors.camera'])
                fail = False
                rng['counter'] = 0
                attempt = root / 'attempt2'
                attempt.mkdir()
                output = run_managed(benchmark, case, lane, root, attempt, SimpleNamespace(command=command), 100, {}, ['native.py', '--kit_args=--enable isaacsim.sensors.camera'])
            self.assertEqual(calls, [0, 2, 2])
            self.assertEqual(len({env['CUDA_CACHE_PATH'] for _, env in private_runs}), 1)
            self.assertEqual(len({env['WORLDAAKIT_ISAAC_RECEIPT'] for _, env in private_runs}), 3)
            for argv, environment in private_runs:
                hooks = [argv[i + 1] for i, item in enumerate(argv) if item == '--hook']
                self.assertEqual([hook.rsplit('.', 1)[-1] for hook in hooks], ['diagnostics:execution_scope', 'channel:client'])
                self.assertEqual(environment['WORLDAAKIT_ROBODOJO_PROGRESS'], '1')
                self.assertTrue(Path(environment['WORLDAAKIT_ROBODOJO_MANAGED']).is_file())
                kit = next(value for value in argv if value.startswith('--kit_args='))
                self.assertEqual(kit.count('--portable-root'), 1)
                self.assertTrue(Path(environment['WORLDAAKIT_ISAAC_RECEIPT']).parent.joinpath('requested.json').is_file())
            self.assertEqual(restores[0]['counter'], 10)
            self.assertEqual(rng['counter'], 20)
            raw = json.loads(output.read_text())
            self.assertEqual(raw['policy'], policy)
            self.assertEqual(raw['recovery']['policy_rng'], 'jax_rng_v1')
            self.assertEqual([row['success'] for row in raw['details'].values()], [False, True, False, True])
            self.assertEqual(len(benchmark.validate_result(output, case)), 4)


def pinned(root, files):
    """A fixture checkout: ``files`` (relative path -> text) and the source record views copy."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / '.worldaakit-source.json').write_text(json.dumps(
        {'source_fingerprint': root.name, 'files': {name: {'sha256': 'fixture'} for name in files}}))
    return root


class RoboDojoHarnessTest(unittest.TestCase):
    def test_native_exit_receipt_requires_a_successful_process(self):
        for code in (0, 7):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                attempt = root / 'tasks/stack_bowls/attempt'
                attempt.mkdir(parents=True)
                # abnormal_episodes=raise: the task is one simulator command, as before it was supervised.
                benchmark = RoboDojo({'episodes': 1, 'abnormal_episodes': 'raise'})
                case = SimpleNamespace(id='stack_bowls', metadata=benchmark.task_definitions()['stack_bowls'])
                native = (root / 'eval_result/RoboDojo/stack_bowls/FixturePolicy'
                          / case.metadata['environment_config']
                          / f"{case.metadata['seed']}_ckpt_name={CKPT_NAME},action_type={case.metadata['action_type']}"
                          / 'worldaakit-attempt/_result.json')
                entry = root / 'src/eval_client/main.py'
                entry.parent.mkdir(parents=True)
                entry.write_text(
                    'from pathlib import Path\nimport sys\n'
                    f'result = Path({str(native)!r})\n'
                    'result.parent.mkdir(parents=True)\n'
                    'result.write_text(\'{"score": 0}\')\n'
                    'print("native result written", flush=True)\n'
                    f'sys.exit({code})\n'
                )
                executor = RuntimeExecutor(RuntimeSpec())

                def command(arguments, *, executor=executor, root=root, **kwargs):
                    return executor.run([sys.executable, *arguments], cwd=kwargs['cwd'],
                        log_dir=root / 'logs', name=kwargs['name'], timeout_seconds=kwargs['timeout_seconds'],
                        environment={**kwargs['environment'],
                                     'PYTHONPATH': str(Path(__file__).parents[2] / 'src')})

                context = SimpleNamespace(work_dir=root, command=command)
                service = {'url': 'http://127.0.0.1:1/fixture-capability', 'model': {'id': 'fixture'}}
                receipt = attempt / 'simulator_exit.json'
                with patch.object(benchmark, 'install_policy', return_value='FixturePolicy'), \
                        patch.object(benchmark, 'hooks', ()):
                    if code:
                        with self.assertRaisesRegex(CommandFailed, 'exit code 7'):
                            benchmark.execute_task(case, service, root, attempt, context, 10)
                        self.assertTrue(native.is_file())  # A result alone must not imply a successful exit.
                        self.assertFalse(receipt.exists())
                        self.assertNotIn('policy', json.loads(native.read_text()))
                    else:
                        self.assertEqual(benchmark.execute_task(case, service, root, attempt, context, 10), native)
                        evidence = json.loads(receipt.read_text())
                        self.assertEqual(evidence['returncode'], 0)
                        self.assertGreater(evidence['duration_seconds'], 0)
                        self.assertEqual(Path(evidence['stdout']).read_text().strip(), 'native result written')
                        self.assertEqual(Path(evidence['stderr']).read_text(), '')
                        self.assertNotIn('fixture-capability', receipt.read_text())
                        self.assertEqual(json.loads(native.read_text())['policy'], service['model'])

    def test_materialize_imports_the_xpolicylab_tree_without_policy_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            simulator = pinned(root / 'robodojo', {'src/eval_client/main.py': '', 'XPolicyLab/policy/Old/deploy.py': ''})
            tree = pinned(root / 'xpolicylab-new-policies', {
                'client_server/ws/model_client.py': '', 'policy/__init__.py': '', 'policy/Pi_05/deploy.yml': '',
                'policy/OpenWAM/deploy.yml': '', 'utils/common.py': ''})
            (root / 'assets').mkdir()
            sources = {'robodojo': simulator, 'xpolicylab-new-policies': tree}
            benchmark = RoboDojo({'action_type': 'joint', 'assets': str(root / 'assets')})
            context = SimpleNamespace(work_dir=root / 'run')
            with patch.object(RoboDojo, 'source_path', side_effect=sources.__getitem__):
                work = benchmark.materialize(context)
                self.assertEqual(benchmark.materialize(context), work)  # reused by later tasks
            self.assertTrue((work / 'src/eval_client/main.py').is_file())
            self.assertTrue((work / 'Assets').is_symlink())
            self.assertTrue((work / 'XPolicyLab/client_server/ws/model_client.py').is_file())
            self.assertTrue((work / 'XPolicyLab/policy/__init__.py').is_file())
            self.assertEqual([p.name for p in (work / 'XPolicyLab/policy').iterdir()], ['__init__.py'])
            self.assertFalse((work / 'observation-render-fix.json').exists())

    def test_the_roboprobe_profile_applies_the_observation_render_fix(self):
        from worldaakit.benchmarks._backends.robodojo import capture_render as fix
        from worldaakit.benchmarks.robodojo import observation_render_fix
        # RoboProbe needs images rendered after its last action, as it always had; the task
        # definitions are the same for every profile.
        self.assertIs(RoboDojoRoboProbe().render_fix(None), True)
        self.assertIs(RoboDojo().render_fix(None), False)
        self.assertNotIn('observation_render_fix', RoboDojo().task_definitions()['stack_bowls'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {str(fix.OBS_MANAGER): fix.COLLECT_FREQ + fix.GET_OBS_DEF,
                     str(fix.EVAL_ENV): ''.join(single for single, _ in fix.CALL_SITES)}
            source, work = pinned(root / 'source', files), pinned(root / 'work', files)
            proof = observation_render_fix(source, work)
            self.assertIn('render_for_capture', (work / fix.OBS_MANAGER).read_text())
            self.assertEqual(observation_render_fix(source, work), proof)   # idempotent across tasks
            for record in proof['files'].values():
                self.assertNotEqual(record['before'], record['after'])
            (work / fix.EVAL_ENV).write_text('unexpected upstream')
            with self.assertRaisesRegex(ValueError, 'render fix'):
                observation_render_fix(source, work)
            # c3af1ac already renders for capture in its own form: the fix leaves it as it is.
            upstream = {str(fix.OBS_MANAGER): fix.COLLECT_FREQ + '    def render_for_capture(self):\n' + fix.GET_OBS_DEF,
                        str(fix.EVAL_ENV): '                if idx % 5 == 0:\n'
                                           '                    self.obs_manager.render_for_capture()\n'
                                           '            self.obs_manager.render_for_capture()\n'
                                           '            data = self.obs_manager.get_obs(env_idx_list=env_idx_list)\n'}
            source, work = pinned(root / 'source2', upstream), pinned(root / 'work2', upstream)
            for record in observation_render_fix(source, work)['files'].values():
                self.assertEqual(record['before'], record['after'])


class EmptyBoundaryTests(unittest.TestCase):
    """An all-unstable batch must seal its queue without inventing outcomes."""

    def test_seals_zero_valid_outcomes_before_first_result_directory_exists(self):
        path = Path(__file__).parents[2] / 'src/worldaakit/benchmarks/_backends/robodojo/managed.py'
        spec = importlib.util.spec_from_file_location('managed_boundary', path)
        managed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(managed)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            resume_path = root / 'resume.json'
            result = {'eval_time': 0, 'success_rate': 0.0, 'score': 0.0, 'details': {}}
            resume = {'success_nums': 0, 'fail_nums': 0, 'unstable_nums': 10,
                      'completed_layout_ids': [], 'abandoned_layout_ids': [], 'details': {}}
            env = SimpleNamespace(save_dir=str(root / 'native-results' / 'first-run'),
                                  eval_result=result, run_id='zero-outcome-boundary', num_envs=10,
                                  seed_manager=SimpleNamespace(seed_list=list(range(65)), idx=10),
                                  persist_resume_manifest=lambda: resume_path.write_text(json.dumps(resume)),
                                  resume_manifest_path=lambda: str(resume_path))
            receipt = root / 'attempt' / 'boundary.json'
            with patch.object(managed, 'rng_state', return_value={'saved': True}), patch.object(
                    sys, '_worldaakit_record_imports', return_value={'origins': {'fixture': '/fixture.py'}},
                    create=True) as capture:
                managed.ManagedRoboDojo(receipt).boundary(env, complete=False)
            saved = json.loads(receipt.read_text())
            self.assertEqual(saved['result'], result)
            self.assertFalse(saved['complete'])
            self.assertEqual(saved['resume']['unstable_nums'], 10)
            self.assertEqual(saved['resume']['success_nums'], 0)
            self.assertEqual(saved['resume']['fail_nums'], 0)
            self.assertEqual(saved['resume']['worldaakit_boundary']['seed_index'], 10)
            self.assertEqual(saved['resume']['worldaakit_boundary']['seed_list'], list(range(65)))
            self.assertEqual(json.loads((Path(env.save_dir) / '_result.json').read_text()), result)
            self.assertTrue(receipt.with_name('boundary-imports.json').is_file())
            capture.assert_called_once_with('managed_batch_boundary')


SERVICE = {'url': 'http://127.0.0.1:9/t', 'model': {'id': 'm', 'version': 'v', 'options': {}, 'content': None}}
LOST = '2026-11-09T00:58:11Z [14,512ms] [Error] [carb.graphics-vulkan.plugin] VkResult: ERROR_DEVICE_LOST\n'


class SimulatorFailureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.logs = self.root / 'logs'
        self.logs.mkdir()
        self.fatal = self.logs / 'task.stderr.log'
        self.fatal.write_text('starting\n' + LOST)
        self.attempt = self.root / 'attempt'
        self.attempt.mkdir()
        (self.attempt / 'manifest.json').write_text('{}')
        self.context = SimpleNamespace(run_dir=self.root, work_dir=self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def bench(self, task='make_toast_random', **options):
        bench = RoboDojo({'tasks': [task], **options})
        with redirect_stderr(io.StringIO()):
            case = list(bench.cases(SimpleNamespace()))[0]
        return bench, case

    def account(self, bench, case):
        error = RuntimeError(f'command failed with exit code -11; see {self.fatal}')
        return bench.account_execution_failure(error, case, SERVICE, self.attempt, self.context)

    def test_device_lost_is_opt_in_and_scoped_to_known_defects(self):
        for options in ({}, {'cuda700_failure_policy': 'score'}):
            bench, case = self.bench(**options)
            self.assertIsNone(self.account(bench, case))
        bench, case = self.bench('stack_bowls', simulator_failure_classes=['vulkan_device_lost'])
        self.assertIsNone(self.account(bench, case))  # healthy task: a crash stays an execution error
        for task, scope in (('make_toast_random', 'known'), ('stack_bowls', 'all'), ('stack_bowls', ['stack_bowls'])):
            bench, case = self.bench(task, simulator_failure_classes=['vulkan_device_lost'], simulator_failure_tasks=scope)
            result = self.account(bench, case)
            self.assertIsNotNone(result, (task, scope))
            self.assertTrue(result.name.startswith('vulkan-device-lost-'))
            rows = bench.validate_result(result, case)
            self.assertEqual(len(rows), case.metadata['episodes'])
            self.assertTrue(all(r['failure_kind'] == 'vulkan_device_lost' and r['accounting_policy'] == SIMULATOR_POLICY
                                for r in rows))

    def test_strict_and_cuda_only_runs_reject_device_lost_records(self):
        bench, case = self.bench(simulator_failure_classes=['vulkan_device_lost'])
        result = self.account(bench, case)
        for options in ({}, {'cuda700_failure_policy': 'score'}):
            strict, _ = self.bench(**options)
            with self.assertRaises(ValueError):
                strict.validate_result(result, case)

    def test_cuda700_keeps_its_policy_and_fields_when_both_match(self):
        self.fatal.write_text(LOST + 'PhysX Internal CUDA error. Simulation cannot continue! Error code 700!\n')
        bench, case = self.bench(cuda700_failure_policy='score', simulator_failure_classes=['vulkan_device_lost'])
        result = self.account(bench, case)
        self.assertTrue(result.name.startswith('cuda700-'))
        rows = bench.validate_result(result, case)
        metrics, detail = failure_statistics(rows)
        self.assertEqual(set(metrics), {'cuda700_failed_tasks', 'cuda700_failed_episodes', 'native_episodes'})
        self.assertEqual(detail['policy'], 'cuda700_as_failure_v1')

    def test_mixed_classes_are_counted_separately(self):
        _, case = self.bench()
        definition = case.metadata
        lost = account_task(benchmark='robodojo', task=case.id, definition=definition, native_rows=[],
                            evidence=crash_evidence('x', [self.fatal], ['vulkan_device_lost']))
        rows = accounted_rows(lost, benchmark='robodojo', task=case.id, definition=definition)
        cuda_log = self.logs / 'other.stderr.log'
        cuda_log.write_text('CUDA error 700\n')
        other = {**definition}
        cuda = account_task(benchmark='robodojo', task='make_toast', definition=other, native_rows=[],
                            evidence=crash_evidence('x', [cuda_log], ['cuda_700']))
        rows += accounted_rows(cuda, benchmark='robodojo', task='make_toast', definition=other)
        metrics, detail = failure_statistics(rows)
        self.assertEqual(metrics['accounted_failed_tasks'], 2)
        self.assertEqual(metrics['accounted_failed_episodes'], 50)
        self.assertEqual(metrics['vulkan_device_lost_failed_episodes'], 25)
        self.assertEqual(metrics['cuda700_failed_episodes'], 25)
        self.assertEqual(detail['classes'], {'cuda_700': 25, 'vulkan_device_lost': 25})
        self.assertEqual(len(detail['policies']), 2)
        self.assertEqual(aggregate_robodojo(rows)[0]['episode_success_rate'], 0)

    def test_crash_classes_and_the_shared_abnormal_policy_count_apart(self):
        bench, case = self.bench(simulator_failure_classes=['vulkan_device_lost'])
        lost = bench.validate_result(self.account(bench, case), case)
        abnormal = [{'benchmark': 'robodojo', 'task': 'stack_bowls', 'dimension': 'precision',
                     'episode_id': f'stack_bowls/abnormal-unresolved-{i:05d}', 'seed': 0, 'layout_id': None,
                     'success': False, 'episode_return': 0.0, 'episode_length': None,
                     'source': 'failure_accounting', 'failure_kind': 'simulator_hang',
                     'accounting_policy': supervision.POLICY, 'native_observation': False} for i in range(3)]
        metrics, detail = failure_statistics(lost + abnormal)
        self.assertEqual(metrics['vulkan_device_lost_failed_episodes'], len(lost))
        self.assertEqual(detail['classes'], {'vulkan_device_lost': len(lost)})
        self.assertEqual(supervision.abnormal_statistics(lost + abnormal)['failed_episodes'], len(lost) + 3)

    def test_supervision_leaves_an_opted_in_crash_to_its_class(self):
        error = RuntimeError(f'command failed with exit code -11; see {self.fatal}')
        bench, case = self.bench(simulator_failure_classes=['vulkan_device_lost'])
        self.assertIs(bench.refine(error, case, self.context), error)
        bench, case = self.bench('stack_bowls', simulator_failure_classes=['vulkan_device_lost'])
        self.assertIs(bench.refine(error, case, self.context), error)  # nothing to diagnose: unchanged
        self.assertIsNone(bench.crash(error, self.context, bench.accounted_classes(case.id)))

    def test_tampered_device_lost_evidence_is_rejected(self):
        bench, case = self.bench(simulator_failure_classes=['vulkan_device_lost'])
        result = self.account(bench, case)
        value = json.loads(result.read_text())
        for field, bad in (('accounting_policy', 'cuda700_as_failure_v1'), ('failed_episodes', 3)):
            with self.assertRaises(ValueError):
                accounted_rows({**value, field: bad}, benchmark='robodojo', task=case.id, definition=case.metadata)
        Path(value['evidence']['logs'][0]['path']).write_text('changed')
        with self.assertRaises(ValueError):
            bench.validate_result(result, case)

    def test_evaluate_reports_classes_and_known_defects(self):
        bench, case = self.bench(simulator_failure_classes=['vulkan_device_lost'])
        result = self.account(bench, case)
        bundle = ArtifactBundle(request_id='t', case_id=case.id,
                                outputs={'episodes': Artifact.file('robot.episode_records', result)})
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            evaluated = bench.evaluate([case], [bundle], SimpleNamespace(run_dir=self.root))
        self.assertIn('Simulator crash counted as failure: tasks=1, episodes=25 (vulkan_device_lost=25)', stderr.getvalue())
        self.assertFalse(evaluated.metadata['protocol_complete'])
        self.assertEqual(evaluated.metadata['simulator_failures']['classes'], {'vulkan_device_lost': 25})
        self.assertIn('make_toast_random', evaluated.metadata['known_simulator_defects'])
        self.assertEqual(evaluated.metadata['simulator_failure_classes'], ['vulkan_device_lost'])
        self.assertEqual(evaluated.metrics['vulkan_device_lost_failed_episodes'], 25)

    def test_known_defect_notice_and_option_validation(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            list(RoboDojo({'tasks': ['store_laptop_and_headphones_random', 'stack_bowls']}).cases(SimpleNamespace()))
        self.assertIn('store_laptop_and_headphones_random', stderr.getvalue())
        self.assertIn(known_issues.UPSTREAM[0], stderr.getvalue())
        self.assertNotIn('stack_bowls', stderr.getvalue())
        quiet = io.StringIO()
        with redirect_stderr(quiet):
            list(RoboDojo({'tasks': ['stack_bowls']}).cases(SimpleNamespace()))
        self.assertEqual(quiet.getvalue(), '')
        for options in ({'simulator_failure_classes': ['segfault']}, {'simulator_failure_classes': 'vulkan_device_lost'},
                        {'simulator_failure_tasks': 'some'}):
            with self.assertRaises(ValueError):
                RoboDojo({'tasks': ['stack_bowls'], **options}).task_definitions()


if __name__ == '__main__':
    unittest.main()
