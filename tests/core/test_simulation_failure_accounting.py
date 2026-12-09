import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from contextlib import redirect_stderr

from worldaakit.benchmarks.robodojo import RoboDojo
from worldaakit.benchmarks._backends.robodojo.results import (account_task, accounted_rows, aggregate_robodojo,
                                                       cuda700_evidence, failure_statistics)
from worldaakit.contracts import Artifact, ArtifactBundle


SERVICE = {'url': 'http://127.0.0.1:9/t', 'model': {'id': 'openwam-alpha-robodojo', 'version': 'v', 'options': {}, 'content': None}}


class FailureAccountingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = self.root / 'fatal.stderr.log'
        self.log.write_text('PhysX error: GPU artiPropagateImpulses2 fail to launch kernel!! 700\n')
        self.benchmark = RoboDojo({"cuda700_failure_policy": "score", 'tasks': ['make_toast_random']})
        self.case = list(self.benchmark.cases(SimpleNamespace()))[0]
        self.evidence = cuda700_evidence('command failed with exit code 99', [self.log])

    def tearDown(self):
        self.tmp.cleanup()

    def account(self, rows=()):
        return account_task(benchmark='robodojo', task=self.case.id, definition=self.case.metadata,
                            native_rows=rows, evidence=self.evidence)

    def rows(self, value):
        return accounted_rows(value, benchmark='robodojo', task=self.case.id, definition=self.case.metadata)

    def prefix(self):
        return [{'benchmark': 'robodojo', 'task': self.case.id, 'dimension': 'generalization',
                 'episode_id': self.case.id + '/layout-7', 'seed': 0, 'layout_id': 7,
                 'success': True, 'episode_return': .75, 'episode_length': 20, 'source': 'sealed-native'}]

    def test_unresolved_slots_count_once_with_native_prefix_unchanged(self):
        prefix = self.prefix()
        value = self.account(prefix)
        rows = self.rows(value)
        self.assertEqual(rows[0], prefix[0])
        self.assertEqual(len(rows), 25)
        metrics, detail = failure_statistics(rows)
        self.assertEqual(metrics['cuda700_failed_tasks'], 1)
        self.assertEqual(metrics['cuda700_failed_episodes'], 24)
        self.assertEqual(detail['native_episodes'], 1)
        metrics, _ = aggregate_robodojo(rows)
        self.assertEqual(metrics['episode_success_rate'], 1/25)
        self.assertEqual(metrics['generalization.score'], 3.0)
        self.assertEqual(self.rows(value), rows)
        with self.assertRaises(ValueError):
            failure_statistics(rows + rows)

    def test_false_error_matches_and_non_cuda_fatal_errors_are_rejected(self):
        for text in ('env0 step: 289 / 700', 'command exited 99', 'PhysX invalid transform',
                     'CUDA out of memory', 'startup timed out after 700 seconds'):
            self.log.write_text(text)
            self.assertIsNone(cuda700_evidence(text, [self.log]))
        for text in ('CUDA error 700', 'CUDA_ERROR_ILLEGAL_ADDRESS',
                     'PhysX Internal CUDA error. Simulation cannot continue! Error code 700!'):
            self.log.write_text(text)
            self.assertIsNotNone(cuda700_evidence(text, [self.log]))

    def test_evidence_counts_scope_and_prefix_tampering_rejected(self):
        value = self.account(self.prefix())
        for field, bad in [('failed_episodes', 25), ('task', 'other'), ('accounting_policy', 'unknown')]:
            changed = {**value, field: bad}
            with self.assertRaises(ValueError):
                self.rows(changed)
        changed = copy.deepcopy(value)
        changed['native_rows'][0]['episode_return'] = 1.
        with self.assertRaises(ValueError):
            self.rows(changed)
        self.log.write_text('changed')
        with self.assertRaises(ValueError):
            self.rows(value)

    def test_full_benchmark_metric_keeps_five_dimension_weighting(self):
        rows = self.rows(self.account())
        for i, dimension in enumerate(('memory', 'precision', 'long-horizon', 'open')):
            rows.append({'benchmark': 'robodojo', 'task': dimension, 'dimension': dimension,
                         'episode_id': str(i), 'success': True, 'episode_return': 1.})
        metrics, _ = aggregate_robodojo(rows)
        self.assertEqual(metrics['avg_score'], 80.)
        self.assertEqual(metrics['avg_success_rate'], .8)
        self.assertAlmostEqual(metrics['episode_success_rate'], 4/29)

    def test_failed_task_still_produces_metrics_and_conditional_notice(self):
        path = self.root / 'accounted.json'
        path.write_text(json.dumps(self.account()))
        bundle = ArtifactBundle(request_id='test', case_id=self.case.id,
                                outputs={'episodes': Artifact.file('robot.episode_records', path)})
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = self.benchmark.evaluate([self.case], [bundle], SimpleNamespace(run_dir=self.root))
        self.assertEqual(result.metrics['episodes'], 25)
        self.assertEqual(result.metrics['episode_success_rate'], 0)
        self.assertEqual(result.metrics['cuda700_failed_tasks'], 1)
        self.assertFalse(result.metadata['protocol_complete'])
        self.assertIn('CUDA 700 counted as failure: tasks=1, episodes=25', stderr.getvalue())
        self.assertEqual(len(result.samples), 25)

    def test_clean_native_run_has_no_failure_fields_or_notice(self):
        bench = RoboDojo({'tasks': ['stack_bowls'], 'episodes': 1})
        case = list(bench.cases(SimpleNamespace()))[0]
        path = self.root / 'clean.json'
        path.write_text(json.dumps({'eval_time': 1, 'score': 50, 'success_rate': 0,
                                    'details': {'0': {'success': False, 'score': .5}}}))
        bundle = ArtifactBundle(request_id='clean', case_id=case.id,
                                outputs={'episodes': Artifact.file('robot.episode_records', path)})
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = bench.evaluate([case], [bundle], SimpleNamespace(run_dir=self.root))
        self.assertFalse(any('cuda700' in key for key in result.metrics))
        self.assertNotIn('cuda700_failures', result.metadata)
        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(result.metrics['generalization.score'], 50.)

    def test_current_command_scope_and_strict_mode(self):
        logs = self.root / 'logs'
        logs.mkdir()
        fatal = logs / 'current.stderr.log'
        fatal.write_text('PhysX CUDA error code 700\n')
        clean = logs / 'new.stderr.log'
        clean.write_text('unrelated error\n')
        attempt = self.root / 'attempt'
        attempt.mkdir()
        (attempt / 'manifest.json').write_text('{}')
        context = SimpleNamespace(run_dir=self.root, work_dir=self.root)
        self.assertIsNone(self.benchmark.account_execution_failure(
            RuntimeError(f'command failed; see {clean}'), self.case, SERVICE, attempt, context))
        strict = RoboDojo({'cuda700_failure_policy': 'error'})
        self.assertIsNone(strict.account_execution_failure(
            RuntimeError(f'command failed; see {fatal}'), self.case, SERVICE, attempt, context))
        result = self.benchmark.account_execution_failure(
            TimeoutError(f'no semantic progress; see {logs / "current.stdout.log"}'),
            self.case, SERVICE, attempt, context)
        self.assertEqual(len(self.benchmark.validate_result(result, self.case)), 25)
        self.assertEqual(json.loads(result.read_text())['policy'], SERVICE['model'])
        fatal.write_text('a later command reused this log filename')
        self.assertEqual(len(self.benchmark.validate_result(result, self.case)), 25)
        recorded = json.loads(result.read_text())['evidence']['logs'][0]
        self.assertEqual(recorded['original_path'], str(fatal.resolve()))
        self.assertTrue(Path(recorded['path']).is_relative_to(attempt/'cuda700-evidence'))


if __name__ == '__main__':
    unittest.main()
