import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import plan_choice as runner
from diagnostics import plan_panel
from diagnostics.plan_choice_report import summarize
from evaluation.functiongemma import encodeCalls


class FixtureDecision:
    def predict(self, arm, view):
        program = [{"name": "decline_request", "arguments": {}}]
        text = encodeCalls(program)
        trace = {"greedy_ids": [], "ranked": [], "proposed": [], "winner": None, "scores": [], "score_steps": 0}
        if arm != "A":
            trace.update(ranked=[program], proposed=[program], winner=0, scores=[-1.0], score_steps=2)
        return text, trace


class PlanChoiceTest(unittest.TestCase):
    def test_source_uses_original_scenario_serialization_for_floats(self):
        model = runner.scenario.file_info(runner.ROOT / "model.py")
        assets = {key: model for key in ("base", "tokenizer", "registry")}
        manifest = {"assets": assets, "code": {"files": [model]}, "recipe": {"rate": 1e-5}}
        source = {"manifest_sha256": runner.scenario.history.digest(manifest), "checkpoint": model}
        with patch.object(runner.diagnose, "read", return_value=manifest):
            self.assertEqual(runner.verified_inputs(source), (assets, runner.ROOT / "model.py"))
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                runner.verified_inputs(dict(source, manifest_sha256=runner.digest(manifest)))

    def test_incomplete_control_keeps_native_receipt(self):
        partial = {"complete": False, "raw_ids": [71] * 512, "raw_text": "incomplete"}
        decision = runner.Decision(None, lambda _: partial, None, None)
        self.assertEqual(decision.predict("A", {"prompt": "same native input"})[0], partial)

    def test_saved_episodes_replay_and_comparisons_keep_full_denominator(self):
        ids = plan_panel.dialogue_ids()
        with tempfile.TemporaryDirectory(dir=runner.ROOT / ".runtime" / "tmp") as tmp, patch.object(
                runner, "OUTPUT", Path(tmp)):
            all_data = {arm: [] for arm in runner.ARMS}
            for arm in runner.ARMS:
                for episode in ids:
                    data = runner.evaluate_one(arm, episode, FixtureDecision())
                    path = runner.result_path(arm, episode)
                    runner.ledger.publish_json(path, {"binding": "fixture", "arm": arm, "episode": episode,
                                                      "sha256": runner.digest(data), "evaluation": data})
                    all_data[arm].append(runner.read_episode(arm, episode, "fixture"))
                with self.assertRaises(ValueError):
                    runner.read_episode(arm, ids[0], "other experiment")
            report = summarize(all_data, ids, plan_panel.panel_sha256())
        self.assertEqual(report["arms"]["A"]["turns"], plan_panel.check_panel()["turns"])
        self.assertEqual(report["arms"]["B"]["dialogues"], len(ids))
        self.assertEqual(report["paired_vs_A"]["C"]["whole_gains"], [])
        self.assertEqual(report["paired_vs_A"]["C"]["identical_input_turns"], report["arms"]["A"]["turns"])
        self.assertEqual(report["paired_C_vs_B"], report["paired_vs_A"]["C"])


if __name__ == "__main__":
    unittest.main()
