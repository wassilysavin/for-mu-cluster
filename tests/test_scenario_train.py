from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics.new_fit_workers import generation
from training import scenario_roots, scenario_train as train
import week_train


class ScenarioTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roots = train.load_roots()
        cls.registry = train.train_registry()
        cls.tokenizer = week_train.load_tokenizer()

    def good(self, raw):
        return generation(self.tokenizer.encode(raw, add_special_tokens=False).ids, 1, self.tokenizer)

    def observed(self, roots):
        records = {}
        for index, root in enumerate(roots):
            stateful = train.trajectory(root, self.registry)
            state, turn, result = next(stateful)
            walker = train.walk(root, self.registry)
            cid, prompt = next(walker)
            for step in range(2):
                self.assertEqual(cid, turn['case_id'])
                raw, _ = train.verified_gold(self.registry, state, turn, result)
                observed = self.good(raw) if index % 2 and step == 0 else generation([50], 1, self.tokenizer)
                observed['prompt_sha256'] = sha256(prompt.encode()).hexdigest()
                records[cid] = observed
                if step == 0:
                    cid, prompt = walker.send(observed)
                    state, turn, result = stateful.send(observed)
                else:
                    with self.assertRaises(StopIteration):
                        walker.send(observed)
        return records

    def test_regeneration_and_family_reservation(self):
        with TemporaryDirectory() as directory:
            rebuilt = Path(directory) / 'roots.jsonl'
            scenario_roots.write(rebuilt)
            self.assertEqual(train.digest(rebuilt), train.TRAIN_SHA)
        pairs = {r['science_pair_sha256'] for r in self.roots}
        self.assertEqual(len(pairs), 4044)
        self.assertTrue(all(int(tag[:2], 16) % 4 for tag in pairs))

    def test_no_root_or_target_hidden_in_session_id(self):
        root = self.roots[0]
        _, prompt = next(train.walk(root, self.registry))
        data = week_train.visible(prompt[prompt.index(week_train.USER_TURN):])
        self.assertEqual(data['history']['session_id'], 'local-session')
        self.assertNotIn(root['root_id'], prompt)
        self.assertNotIn('source_case_ids', prompt)

    def test_cached_tokenization_matches_native_full_bytes(self):
        encode = train.encode_native(self.tokenizer)
        for root in self.roots[::700]:
            frames = train.trajectory(root, self.registry)
            state, row, resolved = next(frames)
            for ix in range(3):
                target, _ = train.verified_gold(self.registry, state, row, resolved)
                data = dict(case_id=row['case_id'], target=target, model_input=train.renderPrompt(
                    self.registry, train.runtime(), state, resolved['question']))
                self.assertEqual(encode(data), week_train.tokenized(data, self.tokenizer))
                if ix < 2:
                    state, row, resolved = frames.send(target)

    def test_actual_exchange_two_can_be_semantic_turn_one(self):
        root = next(r for r in self.roots if r['opening'] == 'separate'
                    and r['turns'][1]['policy']['calls'][0]['arguments'].get('_clarify') is None
                    and r['turns'][2]['policy'] == dict(kind='repeat_answer', target_exchange=2, part=1))
        frames = train.trajectory(root, self.registry)
        next(frames)
        state, row, resolved = frames.send(generation([10] * 512, 1, self.tokenizer))
        self.assertEqual(state['exchanges'][0]['error_code'], 'incomplete_model_output')
        raw, _ = train.verified_gold(self.registry, state, row, resolved)
        state, row, resolved = frames.send(self.good(raw))
        self.assertEqual(state['exchanges'][1]['id'], 'e2')
        self.assertEqual(state['exchanges'][1]['semantic_turn_id'], 't1')
        self.assertEqual(resolved['reference_targets'], ['t1.c1'])

    def test_pending_target_is_recomputed_after_actual_failure(self):
        root = next(r for r in self.roots if r['turns'][2]['policy']['kind'] == 'pending_resolve')
        frames = train.trajectory(root, self.registry)
        next(frames)
        state, row, resolved = frames.send(generation([50], 1, self.tokenizer))
        raw, _ = train.verified_gold(self.registry, state, row, resolved)
        _, _, target = frames.send(self.good(raw))
        self.assertEqual(target['branch'], 'present')
        self.assertEqual(target['reference_targets'], ['t1.p1'])
        frames = train.trajectory(root, self.registry)
        next(frames)
        frames.send(generation([50], 1, self.tokenizer))
        _, _, target = frames.send(generation([50], 1, self.tokenizer))
        self.assertEqual(target['branch'], 'no_compatible_pending')
        self.assertEqual(target['reference_targets'], [])

    def test_duplicate_pending_questions_are_not_bound_arbitrarily(self):
        root = next(r for r in self.roots if r['turns'][2]['policy']['kind'] == 'pending_resolve')
        frames = train.trajectory(root, self.registry)
        next(frames)
        _, _, resolved = frames.send(generation([50], 1, self.tokenizer))
        clarification = resolved['allowed_batches'][0][0]
        raw = train.runtime().encodeCalls([clarification, clarification])
        state, _, result = frames.send(self.good(raw))
        self.assertEqual(len(state['semantic']['pending']), 2)
        self.assertEqual(result['branch'], 'no_compatible_pending')
        self.assertEqual(result['reference_targets'], [])

    def test_retry_can_follow_a_real_failure_in_exchange_two(self):
        root = next(r for r in self.roots if r['opening'] == 'separate'
                    and r['turns'][2]['policy']['kind'] == 'retry')
        frames = train.trajectory(root, self.registry)
        state, row, resolved = next(frames)
        raw, _ = train.verified_gold(self.registry, state, row, resolved)
        frames.send(self.good(raw))
        state, row, resolved = frames.send(generation([50], 1, self.tokenizer))
        self.assertEqual(resolved['reference_targets'], ['e2'])
        self.assertEqual(resolved['allowed_batches'][0][1:], root['turns'][1]['policy']['calls'])
        train.verified_gold(self.registry, state, row, resolved)

    def test_staging_is_restartable_and_rejects_aliases_before_truncation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'scenario-training.jsonl'
            partial = path.with_suffix('.partial')
            partial.write_bytes(b'unfinished content from an interrupted build')
            with train.staging_file(path) as handle:
                handle.write(b'complete')
            self.assertEqual(path.read_bytes(), b'complete')
            self.assertFalse(partial.exists())
            original = Path(temp) / 'unrelated'
            original.write_bytes(b'preserve')
            os.link(original, partial)
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                with train.staging_file(path):
                    self.fail('writing through a hardlink')
            self.assertEqual(original.read_bytes(), b'preserve')
            partial.unlink()
            partial.symlink_to(original)
            with self.assertRaises(OSError):
                with train.staging_file(path):
                    self.fail('writing through a symlink')
            self.assertEqual(original.read_bytes(), b'preserve')

    def test_native_replay_integrity_and_materialization_resume(self):
        roots = self.roots[:4]
        ids = sorted(train.replay_ids(self.registry))[:4]
        records = self.observed(roots)
        with TemporaryDirectory() as directory, patch.object(train, 'load_roots', return_value=roots), \
                patch.object(scenario_roots, 'COUNT', 4), patch.object(train, 'replay_ids', return_value=set(ids)):
            path = Path(directory)
            bad = {k: dict(v) for k, v in records.items()}
            bad[next(iter(bad))]['prompt_sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'rollout input differs'):
                train.prepare(path, bad)
            self.assertEqual(list(path.iterdir()), [])
            bad = {k: dict(v) for k, v in records.items()}
            bad[next(iter(bad))]['raw_text'] += 'changed'
            with self.assertRaisesRegex(ValueError, 'generated IDs disagree'):
                train.prepare(path, bad)
            plans, exposure = train.prepare(path, records)
            self.assertEqual(exposure['presentations'], 16)
            self.assertEqual(exposure['parent_responses'], 8)
            self.assertGreater(exposure['parent_outcomes']['parent_error'], 0)
            with plans['new'].path.open('rb') as stream:
                _, cids = plans['new'].batch(stream, 0, 4)
                self.assertEqual(len(cids), 4)
            self.assertEqual(train.prepare(path, records)[1], exposure)
            with plans['new'].path.open('ab') as stream:
                stream.write(b'{}\n')
            with self.assertRaisesRegex(ValueError, 'Changed materialized TRAIN'):
                train.prepare(path, records)


if __name__ == '__main__':
    unittest.main()
