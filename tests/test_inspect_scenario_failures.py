"""Verify read-only CPU replay against published scenario inputs and synthetic responses."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import scenario_compare as sc
from diagnostics.inspect_scenario_failures import replay_shard
from private_runtime import private_directory


WORKER = "b" * 64


class ScenarioReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = sc.scenario_dev.load_panel()

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory(dir=private_directory(sc.ROOT, ".runtime/tmp")))
        self.path = Path(directory) / "gpu-0.jsonl"

    def dialogue(self, family):
        root = next(r["dialogue_id"] for r in self.panel.plan if r["design_family"] == family)
        return [r for r in self.panel.plan if r["dialogue_id"] == root]

    def fixture(self, rows, *, bad_turn=None, overflow=False):
        core = sc.api()
        harness = sc.scenario_dev.make_harness(core)
        state = harness.initial(self.panel.registry, rows[0])
        receipts = []
        for row in rows:
            resolved = harness.resolve(row, state)
            prompt = sc.renderPrompt(self.panel.registry, core, state, resolved["question"])
            if overflow:
                gen = {"provider_kind": "functiongemma", "raw_text": "", "raw_ids": [],
                       "error": "context_overflow", "complete": False}
            else:
                calls = resolved["allowed_batches"][-1]
                if row["turn_index"] == bad_turn:
                    calls = [{"name": "unknown_fixture_function", "arguments": {}}]
                gen = {"provider_kind": "functiongemma", "raw_text": core.encodeCalls(calls),
                       "raw_ids": [50], "complete": True, "finish_reason": "complete_batch",
                       "input_sha256": sc.digest(prompt)}
            gen["diagnostic_worker_sha256"] = WORKER
            obs = sc.full_observation(self.panel, harness, row, state, resolved, prompt, gen)
            state = obs["after"]
            receipts.append(sc.compactObservation(obs))
        return receipts

    def write(self, saved):
        data = b"".join((json.dumps(item, ensure_ascii=False) + "\n").encode() for item in saved)
        self.path.write_bytes(data)
        return {"bytes": len(data), "sha256": sha256(data).hexdigest()}

    def replay(self, rows, *, receipt=None):
        coverage = {r["dialogue_id"]: {"missing_functions": set()} for r in rows if r["dialogue_id"]}
        return list(replay_shard(self.panel, rows, self.path, WORKER, coverage, receipt=receipt))

    def test_own_error_precedes_a_legitimate_request_to_clarify(self):
        rows = self.dialogue("exchange_four")
        saved = self.fixture(rows, bad_turn=4)
        self.assertEqual(saved[3]["delivered"]["outcome"], "error")
        self.assertEqual(saved[-1]["expected_model_call_batches"],
                         [[{"name": "clarify_reference", "arguments": {"kind": "answer"}}]])
        receipt = self.write(saved)
        original_open = Path.open

        def read_only(path, mode="r", *args, **kwargs):
            if path == self.path:
                self.assertIn(mode, ("r", "rb"))
            return original_open(path, mode, *args, **kwargs)

        with (
            patch.object(Path, "open", new=read_only),
            patch.object(sc.diagnose, "student_provider", side_effect=self.fail),
        ):
            turns = self.replay(rows, receipt=receipt)
        self.assertEqual([r["case_id"] for r in rows], [turn["case_id"] for turn in turns])

    def test_equivalent_nonfirst_allowed_call_passes(self):
        rows = self.dialogue("intake")
        saved = self.fixture(rows)
        last = saved[-1]
        self.assertGreater(len(last["expected_model_call_batches"]), 1)
        self.assertTrue(last["success"])
        self.assertEqual(sc.api().decodeCalls(last["generation"]["raw_text"]), last["expected_model_call_batches"][-1])
        self.write(saved)
        self.assertEqual(len(self.replay(rows)), len(rows))

    def test_overflow_without_input_hash_and_rejected_infrastructure_failure(self):
        rows = self.dialogue("intake")[:1]
        saved = self.fixture(rows, overflow=True)
        self.assertNotIn("input_sha256", saved[0]["generation"])
        self.write(saved)
        self.assertEqual(len(self.replay(rows)), 1)
        for key, value in (("input_sha256", "z" * 64), ("error", "inference_failed")):
            with self.subTest(key=key):
                altered = deepcopy(saved)
                altered[0]["generation"][key] = value
                self.write(altered)
                with self.assertRaises(ValueError):
                    self.replay(rows)

    def test_rejects_unbound_reordered_missing_extra_or_changed_receipts(self):
        rows = self.dialogue("intake")
        saved = self.fixture(rows)
        for label, key, value in (
            ("worker", "diagnostic_worker_sha256", "c" * 64),
            ("input", "input_sha256", "0" * 64),
            ("answer", "delivered_sha256", "0" * 64),
            ("grade", "success", False),
        ):
            with self.subTest(label=label):
                altered = deepcopy(saved)
                target = altered[0]["generation"] if label in ("worker", "input") else altered[0]
                target[key] = value
                self.write(altered)
                with self.assertRaises(ValueError):
                    self.replay(rows)
        for label, data in (("reordered", saved[::-1]), ("missing", saved[:-1]), ("extra", saved + saved[:1])):
            with self.subTest(label=label):
                self.write(data)
                with self.assertRaises(ValueError):
                    self.replay(rows)
        receipt = self.write(saved)
        for wrong in (dict(receipt, sha256="d" * 64), dict(receipt, bytes=receipt["bytes"] + 1)):
            with self.assertRaises(ValueError):
                self.replay(rows, receipt=wrong)
        incomplete = self.path.read_bytes().rstrip(b"\n")
        self.path.write_bytes(incomplete)
        with self.assertRaises(ValueError):
            self.replay(rows)
        self.assertEqual(self.path.read_bytes(), incomplete)


if __name__ == "__main__":
    unittest.main()
