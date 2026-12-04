import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import plan_choice
import plan_choice_expanded as expanded
from diagnostics import plan_choice_budget_compat as compat
from evaluation.functiongemma import encodeCalls
from source_provenance import archived_record


class FixtureDecision:
    def predict(self, arm, view):
        output = encodeCalls([{"name": "decline_request", "arguments": {}}])
        return output, {"greedy_ids": [], "ranked": [], "proposed": [], "scores": [],
                        "winner": None, "score_steps": 0}


class ExpandedRunnerTests(unittest.TestCase):
    def test_published_five_hour_run_keeps_receipt_binding_after_budget_upgrade(self):
        worker = expanded.load_worker()
        source = {"result": {}, "manifest_sha256": "fixture", "checkpoint": {}}
        current = expanded.experiment_identity(worker, "panel", source, {})
        current["time_budget"] = {"hours": 5, "started": 1000, "pilot_seconds_charged": 300,
                                  "end": 18700, "compute_end": 18460}
        old = {**current, "files": [archived_record(expanded.ROOT, compat.ORIGINAL, item["path"])
                                    for item in current["files"] if item["path"] != compat.COMPAT_FILE]}
        saved = {"protocol": old, "hardware": {"gpu": "fixture"}}
        with tempfile.TemporaryDirectory(dir=expanded.private_directory(expanded.ROOT, ".runtime/tmp")) as tmp:
            path = Path(tmp) / "experiment.json"
            expanded.ledger.publish_json(path, saved)
            data = path.read_bytes()
            with patch.object(expanded.run, "four_gpu_identity", return_value=saved["hardware"]):
                manifest = expanded.select_manifest(path, current, False)
            self.assertEqual(expanded.digest(manifest), expanded.digest(saved))
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(expanded.select_manifest(path, current, True), manifest)
            self.assertEqual(expanded.diagnose.read(path.with_name("budget-controller-update.json"))[
                "original_manifest_sha256"], expanded.digest(saved))
            for name in ("model.py", "diagnostics/plan_choice_budget.py"):
                altered = [{**entry, "sha256": "bad"} if entry["path"] == name else entry
                           for entry in current["files"]]
                with self.assertRaises(ValueError):
                    expanded.select_manifest(path, {**current, "files": altered}, True)
            with self.assertRaises(ValueError):
                expanded.select_manifest(path, {**current, "panel": "different"}, True)

    def test_soft_cutoff_applies_before_each_prediction_and_preserves_real_errors(self):
        class Predictor:
            def predict(self, arm, view):
                if arm == "bad":
                    raise ValueError("provider failed")
                return view

        worker = SimpleNamespace(Decision=Predictor)
        expanded.stop_before_next_turn(worker, 1000)
        predict = worker.Decision().predict
        with patch.object(expanded, "time", return_value=939.99):
            self.assertEqual(predict("A", "question"), "question")
            with self.assertRaisesRegex(ValueError, "provider failed"):
                predict("bad", "question")
        with patch.object(expanded, "time", return_value=940):
            with self.assertRaises(expanded.ComputeCutoff):
                predict("A", "question")

    def test_confirmed_prefix_ends_before_a_gap_and_rounds_down_to_whole_blocks(self):
        ids = tuple(range(64))
        self.assertEqual(expanded.completed_prefix(ids, set(ids) - {16}), ids[:16])
        self.assertEqual(expanded.completed_prefix(ids, set(ids) - {30}), ids[:16])
        self.assertEqual(expanded.completed_prefix(ids, set(ids) - {1}), ())
        self.assertEqual(expanded.completed_prefix(ids, set(ids)), ids)

    def test_report_before_first_manifest_needs_no_previous_run_or_gpu(self):
        with tempfile.TemporaryDirectory(dir=expanded.private_directory(expanded.ROOT, ".runtime/tmp")) as tmp:
            with patch.object(expanded, "OUTPUT", Path(tmp)), redirect_stdout(StringIO()) as capture:
                expanded.execute(report_only=True)
            self.assertIn("0/256", capture.getvalue())

    def test_isolated_worker_binds_implementations_without_changing_pilot(self):
        worker = expanded.load_worker()
        self.assertIsNot(worker.plan_panel, plan_choice.plan_panel)
        self.assertEqual(worker.NAME, expanded.NAME)
        self.assertNotEqual(worker.OUTPUT, plan_choice.OUTPUT)
        self.assertEqual(len(plan_choice.plan_panel.dialogue_ids()), 12)
        self.assertEqual(worker.Decision.predict.__code__, plan_choice.Decision.predict.__code__)
        source = {"result": {}, "manifest_sha256": "fixture", "checkpoint": {}}
        recipe = expanded.experiment_identity(worker, "test-panel", source, {})
        self.assertEqual(recipe["name"], expanded.NAME)
        self.assertEqual(recipe["panel"], "test-panel")
        for path in ("plan_choice.py", "plan_choice_expanded.py", "diagnostics/plan_panel_expanded.py",
                     "diagnostics/plan_choice_uncertainty.py", "diagnostics/native_plan_scores.py"):
            self.assertIn(worker.scenario.file_info(expanded.ROOT / path), recipe["files"])

    def test_partial_subset_results_replay_with_all_pairs_and_no_pilot_reads(self):
        sample = expanded.plan_panel_expanded
        by_family = {}
        for episode, family in sample.dialogue_families().items():
            by_family.setdefault(family, episode)
        ids = tuple(list(by_family.values())[:4])
        complete = ids[:2] + ids[3:]
        worker = expanded.load_worker()
        with tempfile.TemporaryDirectory(dir=expanded.private_directory(expanded.ROOT, ".runtime/tmp")) as tmp:
            worker.OUTPUT = Path(tmp)
            for arm in worker.ARMS:
                for episode in complete:
                    result = worker.evaluate_one(arm, episode, FixtureDecision())
                    expanded.ledger.publish_json(worker.result_path(arm, episode), {
                        "binding": "fixture", "arm": arm, "episode": episode,
                        "sha256": expanded.digest(result), "evaluation": result})
            case = SimpleNamespace(row={"case_id": "control"}, prompt="control",
                                   student={"generation": {"raw_ids": [50]}})
            for gpu in range(4):
                expanded.ledger.publish_json(worker.OUTPUT / f"control-{gpu}.json",
                                             {"binding": "fixture", **worker.control_record(case)})
            with patch.object(worker, "original_control", return_value=case), patch.object(expanded, "BLOCK", 2):
                with redirect_stdout(StringIO()) as capture:
                    expanded.report_progress(worker, ids, sample.panel_sha256(), "fixture", None, None)
                self.assertIn("3/4 dialogues", capture.getvalue())
                self.assertIn("prefix: 2/4 dialogues", capture.getvalue())
                report = expanded.diagnose.read(worker.OUTPUT / "result-prefix-2.json")["result"]
                self.assertEqual(report["arms"]["A"]["dialogues"], 2)
                self.assertEqual(report["evaluated_prefix"], list(ids[:2]))
                self.assertEqual(report["planned_dialogues"], 4)
                self.assertFalse((worker.OUTPUT / "result.json").exists())
                self.assertEqual(set(report["family_contrasts"]), {"B_vs_A", "C_vs_A", "C_vs_B"})
                self.assertEqual(len(report["family_contrasts"]["C_vs_B"]["designs"]), 2)
                with self.assertRaisesRegex(ValueError, "greedy parity"):
                    expanded.report_progress(worker, ids, sample.panel_sha256(), "wrong", None, None)


if __name__ == "__main__":
    unittest.main()
