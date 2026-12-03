"""Check that paired inputs contain the student's recorded history, including its errors."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import scenario_compare as sc
from diagnostics.paired_teacher_cases import iter_shard, load_source
from private_runtime import private_directory


class PairedTeacherCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full_panel = sc.scenario_dev.load_panel()

    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory(dir=private_directory(sc.ROOT, '.runtime/tmp')))
        self.output = Path(tmp)
        self.enterContext(patch.object(sc, 'OUTPUT', self.output))

    def student_shard(self):
        panel = self.full_panel
        dialogue = next(r['dialogue_id'] for r in panel.plan if r['design_family'] == 'exchange_four')
        rows = [r for r in panel.plan if r['dialogue_id'] == dialogue]
        panel = SimpleNamespace(registry=panel.registry, plan=rows, bundleHash=panel.bundleHash)
        gpu = sc.shardOf(rows[0], 4)
        checkpoint = {'sha256': 'c' * 64}
        source = {'manifest_sha256': 'a' * 64, 'bundle_sha256': panel.bundleHash,
                  'checkpoint': checkpoint, 'shards': [None] * 4}
        worker = sc.history.digest([source['manifest_sha256'], 'new', checkpoint, gpu])
        core = sc.api()
        harness = sc.scenario_dev.make_harness(core)
        state = harness.initial(panel.registry, rows[0])
        path = self.output / 'eval' / 'new' / f'gpu-{gpu}.jsonl'
        path.parent.mkdir(parents=True)
        with path.open('w', encoding='utf-8') as stream:
            for row in rows:
                resolved = harness.resolve(row, state)
                prompt = sc.renderPrompt(panel.registry, core, state, resolved['question'])
                calls = resolved['allowed_batches'][0]
                if row['turn_index'] == 4:
                    calls = [{'name': 'unknown_fixture_function', 'arguments': {}}]
                gen = {'provider_kind': 'functiongemma', 'raw_text': core.encodeCalls(calls),
                       'raw_ids': [50], 'complete': True, 'finish_reason': 'complete_batch',
                       'input_sha256': sc.digest(prompt), 'diagnostic_worker_sha256': worker}
                obs = sc.full_observation(panel, harness, row, state, resolved, prompt, gen)
                stream.write(json.dumps(sc.compactObservation(obs)) + '\n')
                state = obs['after']
        source['shards'][gpu] = sc.file_info(path)
        return panel, source, gpu, path

    def test_fixed_history_includes_actual_failure_and_reuses_all_student_answers(self):
        panel, source, gpu, path = self.student_shard()
        saved = path.read_bytes()
        with patch.object(sc.diagnose, 'student_provider', side_effect=self.fail):
            cases = list(iter_shard(panel, source, gpu))
        self.assertEqual([c.row['case_id'] for c in cases], [r['case_id'] for r in panel.plan])
        for case, record in zip(cases, saved.splitlines(), strict=True):
            self.assertEqual(sc.digest(case.prompt), json.loads(record)['generation']['input_sha256'])
            self.assertEqual(sc.compactObservation(case.student), json.loads(record))
        fourth, fifth = cases[3:5]
        self.assertEqual(fifth.before, fourth.student['after'])
        self.assertEqual(fifth.before['exchanges'][-1]['outcome'], 'error')
        self.assertEqual(cases[-1].resolved['allowed_batches'], [[{'name': 'clarify_reference', 'arguments': {'kind': 'answer'}}]])
        self.assertEqual(path.read_bytes(), saved)

    def test_rejects_wrong_panel_worker_file_and_generation_input(self):
        panel, source, gpu, path = self.student_shard()
        with self.assertRaisesRegex(ValueError, 'source panel'):
            list(iter_shard(panel, dict(source, bundle_sha256='0' * 64), gpu))
        with self.assertRaisesRegex(ValueError, 'unexpected case or worker'):
            list(iter_shard(panel, dict(source, checkpoint={'sha256': '0' * 64}), gpu))
        saved = path.read_bytes()
        data = saved.replace(b'"input_sha256": "', b'"input_sha256": "0', 1)
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'path or size mismatch'):
            next(iter_shard(panel, source, gpu))
        source['shards'][gpu] = sc.file_info(path)
        with self.assertRaisesRegex(ValueError, 'model input differs'):
            next(iter_shard(panel, source, gpu))
        for invalid_gpu in (True, 4):
            with self.assertRaisesRegex(ValueError, 'GPU shard'):
                next(iter_shard(panel, source, invalid_gpu))

    def test_source_links_only_verified_new_checkpoint_and_its_shards(self):
        panel = self.full_panel
        manifest = {'protocol': sc.NAME, 'plan_sha256': sc.history.digest(panel.plan),
                    'bundle_sha256': panel.bundleHash, 'train_roots': sc.file_info(sc.TRAIN),
                    'dev': sc.file_info(sc.DEV), 'assets': {'registry': sc.file_info(sc.scenario_dev.REGISTRY)}}
        manifest_path = self.output / 'experiment.json'
        manifest_path.write_text(json.dumps(manifest))
        report_path = self.output / 'result.json'
        report_path.write_text('{}')
        checkpoint = {'sha256': 'a' * 64}
        shards = [{'path': f'eval/new/gpu-{i}.jsonl'} for i in range(4)]
        result = {'manifest_sha256': sc.history.digest(manifest),
                  'models': {'new': {'checkpoint': checkpoint, 'shards': shards, 'scores': {}}}}
        with (patch.object(sc.scenario_dev, 'load_panel', return_value=panel),
              patch.object(sc, 'completed_report', return_value=result) as verify):
            loaded, source = load_source()
            self.assertIs(loaded, panel)
            self.assertEqual(source, {'result': sc.file_info(report_path), 'manifest_sha256': result['manifest_sha256'],
                                      'bundle_sha256': panel.bundleHash, 'checkpoint': checkpoint,
                                      'shards': shards, 'scores': {}})
            verify.assert_called_once_with(report_path, manifest, panel)
            manifest['plan_sha256'] = '0' * 64
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'turn order'):
                load_source()
            self.assertEqual(verify.call_count, 1)


if __name__ == '__main__':
    unittest.main()
