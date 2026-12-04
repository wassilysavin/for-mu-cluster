import json
import unittest
from collections import Counter

from diagnostics import plan_panel_expanded as panel
from eval_tools.diagnose_dev import full_observation
from evaluation import api
from evaluation.history_train import renderPrompt
from training import scenario_dev


class ExpandedPanelTest(unittest.TestCase):
    def test_stratified_selection_and_oracle(self):
        manifest = json.loads(scenario_dev.ASSET.read_bytes())
        ids = panel.dialogue_ids()
        cases = {f"sdv1-{i:04}": item for i, item in enumerate(manifest["scenarios"], 1)}
        counts = Counter((cases[k]["design"], cases[k]["variant"]) for k in ids)
        expected = {(f, v): 4 for f in scenario_dev.SEMANTIC_FAMILIES for v in range(4)}
        self.assertEqual(len(set(ids)), 256)
        self.assertEqual(counts, expected)
        for i in range(4):
            self.assertEqual({(cases[k]["design"], cases[k]["variant"]) for k in ids[i::4]}, set(expected))
        for start in range(0, len(ids), 16):
            chunk = ids[start:start + 16]
            self.assertEqual(Counter(cases[k]["design"] for k in chunk), dict.fromkeys(scenario_dev.SEMANTIC_FAMILIES, 1))
        for start in range(0, len(ids), 64):
            chunk = ids[start:start + 64]
            self.assertEqual(Counter((cases[k]["design"], cases[k]["variant"]) for k in chunk), dict.fromkeys(expected, 1))
            for gpu in range(4):
                self.assertEqual({cases[k]["design"] for k in chunk[gpu::4]}, set(scenario_dev.SEMANTIC_FAMILIES))
        turn_counts = Counter(row["dialogue_id"] for row in scenario_dev.load_panel().plan)
        self.assertEqual([sum(turn_counts[k] for k in ids[gpu::4]) for gpu in range(4)], [224] * 4)
        self.assertEqual(panel.dialogue_families(), {k: cases[k]["design"] for k in ids})
        self.assertEqual(panel.panel_sha256(), "2005edd1731a88e240c14cf8d5e491b1d68fc1c0f017b4a6338cf8f96ac1065a")
        checked = panel.check_panel()
        self.assertEqual((checked["dialogues"], checked["turns"], checked["executed_alternatives"],
                          checked["domain_functions"]), (256, 896, 1056, 87))

    def test_actual_history_and_grades_match_the_original_scenario_evaluator(self):
        source = scenario_dev.load_panel()
        identifier = next(k for k, f in panel.dialogue_families().items() if f == "exchange_four")
        original_rows = [r for r in source.plan if r["dialogue_id"] == identifier]
        core = api()
        harness = scenario_dev.make_harness(core)
        state = harness.initial(source.registry, original_rows[0])
        expected, outputs = [], []
        for row in original_rows:
            resolved = harness.resolve(row, state)
            prompt = renderPrompt(source.registry, core, state, resolved["question"])
            batch = resolved["allowed_batches"][0]
            text = core.encodeCalls(batch)
            if row["turn_index"] == 4:
                # The last question points to this particular reply even after a later success.
                output = {"raw_text": "partial", "raw_ids": [71] * 512, "complete": False}
                generation = {**output, "provider_kind": "functiongemma", "finish_reason": "length"}
            else:
                generation = {"raw_text": text, "complete": True}
                output = text
            expected.append(full_observation(source, harness, row, state, resolved, prompt, generation))
            outputs.append(output)
            state = expected[-1]["after"]

        calls = iter(outputs)
        def predict(view):
            self.assertEqual(set(view), {"question", "history", "prompt", "tools", "state"})
            self.assertNotIn(identifier, view["prompt"])
            view["state"]["exchanges"].clear()
            return next(calls)

        result = panel.evaluate(predict, dialogue_ids=[identifier])
        for actual, old in zip(result["rows"], expected, strict=True):
            for key in ("success", "critical_status", "prompt_sha256", "policy_branch", "case_id",
                        "before_visible_history_sha256", "selected_reference_targets", "failure_category"):
                self.assertEqual(actual[key], old[key], key)
            self.assertEqual(actual["allowed_batches"], old["expected_model_call_batches"])
            self.assertEqual(actual["generation"], old["after"]["exchanges"][-1].get("generation"))
        self.assertEqual(result["rows"][-1]["allowed_batches"], [
            [{"name": "clarify_reference", "arguments": {"kind": "answer"}}]])
        self.assertEqual(result["summary"]["whole_dialogues"]["passed"], 0)
        for invalid in ([], [identifier, identifier], ["unplanned"]):
            with self.assertRaises(ValueError):
                panel.evaluate(predict, dialogue_ids=invalid)


if __name__ == "__main__":
    unittest.main()
