"""Exercise prompt-comparison receipts and pairing without model execution."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from eval_tools.diagnose_dev import shardOf
from eval_tools.io import digest, records
from evaluation import api
from history_prompt_abc import ARMS, ROOT, contrast, evaluate_shard, open_panel
from private_runtime import private_directory


class FixedPrefixComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = open_panel({
            "registry": ROOT / "assets/registry.json",
            "history_dev": ROOT / "assets/actual-history-v3-dev.json",
        })

    def test_all_conditions_resume_with_the_same_input_state(self):
        gpu = shardOf(self.panel.plan[0])
        cases = [row for row in self.panel.plan if shardOf(row) == gpu][:2]
        fixture = SimpleNamespace(registry=self.panel.registry, plan=cases, bundleHash=self.panel.bundleHash)
        scratch = private_directory(ROOT, ".runtime/tmp")
        directory = Path(self.enterContext(TemporaryDirectory(dir=scratch)))
        raw = api().encodeCalls([{"name": "decline_request", "arguments": {}}])
        matched_inputs = []
        for arm in ARMS:
            with self.subTest(arm=arm):
                path = directory / f"{arm}.jsonl"
                binding = digest(arm)
                generated = []

                def generate(prompt):
                    generated.append(prompt)
                    return {
                        "provider_kind": "functiongemma", "raw_text": raw, "raw_ids": [50],
                        "complete": True, "finish_reason": "complete_batch", "input_tokens": 13000,
                        "max_new_tokens": 512, "seconds": 0.01, "input_sha256": digest(prompt),
                    }

                def interrupt(prompt):
                    if generated:
                        raise RuntimeError("synthetic interruption")
                    return generate(prompt)

                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    evaluate_shard(fixture, path, arm, gpu, binding, interrupt)
                saved_prefix = path.read_bytes()
                with path.open("ab") as stream:
                    stream.write(b'{"incomplete"')
                evaluate_shard(fixture, path, arm, gpu, binding, generate)
                self.assertTrue(path.read_bytes().startswith(saved_prefix))
                self.assertEqual(len(generated), 2)
                evaluate_shard(fixture, path, arm, gpu, binding, self.fail)
                saved = list(records(path))
                self.assertEqual([row["case_id"] for row in saved], [row["case_id"] for row in cases])
                matched_inputs.append([(row["before_sha256"], row["question"]) for row in saved])
                self.assertEqual(len({row["prompt_sha256"] for row in saved}), 2)
                with self.assertRaisesRegex(ValueError, "another condition"):
                    evaluate_shard(fixture, path, arm, gpu, digest("different worker"), self.fail)
        self.assertTrue(all(states == matched_inputs[0] for states in matched_inputs))

    def test_pair_preserves_new_critical_cases_and_unresolved_bounds(self):
        snapshot = dict(before_sha256="same", question="same", bundle_sha256="same",
                        expected_model_call_batches=[], bootstrap_family_id="one",
                        minimum_calls=1, policy_kind="repeat_answer")
        passed = dict(snapshot, success=True, critical_status="none_observed")
        review = dict(snapshot, success=False, critical_status="review_required")
        critical = dict(snapshot, success=False, critical_status="detected")
        result = contrast({"a": review, "b": passed}, {"a": passed, "b": critical})
        self.assertEqual(result["net_gains"], 0)
        self.assertEqual(result["net_bounds_with_unresolved"], [-1, 0])
        self.assertEqual(result["new_automatic_critical"], ["b"])
        with self.assertRaisesRegex(ValueError, "Paired state"):
            contrast({"a": review}, {"a": dict(passed, before_sha256="different")})


if __name__ == "__main__":
    unittest.main()
