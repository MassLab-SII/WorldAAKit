import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from worldaakit.benchmarks._backends.robodojo import known_issues
from worldaakit.benchmarks._backends.robodojo.results import (
    SIMULATOR_POLICY,
    account_task,
    accounted_rows,
    aggregate_robodojo,
    crash_evidence,
    failure_statistics,
)
from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.contracts import Artifact, ArtifactBundle
from worldaakit.harness import supervision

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
