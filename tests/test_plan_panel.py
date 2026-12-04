import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnostics.plan_panel import (call, check_open_overlap, check_panel, dialogue_ids,
                                    evaluate, panel_sha256)
from evaluation.functiongemma import encodeCalls


def native(name, **args):
    return encodeCalls([call(name, **args)])


class OwnHistoryPanelTest(unittest.TestCase):
    def test_oracle_and_contrast_controls(self):
        detail = check_panel()
        self.assertEqual((len(dialogue_ids()), 29, 3),
                         (detail["dialogues"], detail["turns"], detail["counterfactual_pairs"]))
        self.assertEqual(detail["panel_sha256"], panel_sha256())
        self.assertEqual(len(set(dialogue_ids())), 12)
        self.assertEqual(detail["panel_sha256"], "07f2846a78a80f2473d625ef581862e16878f1fa7fb65ced19687f9358c2a6a7")

    def test_same_message_requires_different_existing_exchange(self):
        def choose(view):
            self.assertEqual(set(view), {"question", "prompt", "history", "state", "tools"})
            self.assertNotIn("labels-early", view["prompt"])
            view["state"]["exchanges"].clear()  # Callback cannot mutate the live trajectory.
            if len(view["history"]["exchanges"]) == 2:
                return native("repeat_exchange", target="e1")
            return "not a native program"
        scores = evaluate(choose, dialogue_ids=["labels-early", "labels-late"])
        early, late = scores["rows"][2], scores["rows"][5]
        self.assertEqual(early["question"], late["question"])
        self.assertNotEqual(early["before_visible_history_sha256"], late["before_visible_history_sha256"])
        self.assertTrue(early["success"])
        self.assertEqual(late["failure_category"], "wrong_reference")
        self.assertEqual(scores["summary"]["whole_dialogues"]["passed"], 0)

    def test_actual_failure_changes_retry_and_missing_answer(self):
        history = []
        def predict(view):
            history.append(view["history"])
            if not view["history"]["exchanges"]:
                return {"error": "context_overflow"}
            return encodeCalls([call("retry_exchange", target="e1"),
                                call("explain_parameter_data_matching", subject="height", reference="stimulus_file_height")])
        scores = evaluate(predict, dialogue_ids=["redo-matching"])
        first, retry = scores["rows"]
        self.assertEqual(first["error_code"], "context_overflow")
        self.assertEqual(history[1]["exchanges"][0]["assistant"], first["assistant"])
        self.assertTrue(retry["success"])
        self.assertEqual(retry["selected_reference_targets"], ["e1"])
        incomplete = {"raw_text": "broken", "raw_ids": [2, 4], "complete": False}
        outcome = evaluate(lambda _: incomplete, dialogue_ids=["redo-matching"])["rows"][0]
        self.assertEqual(outcome["error_code"], "incomplete_model_output")
        self.assertEqual(outcome["generation"]["token_ids"], [2, 4])
        scores = evaluate(lambda _: [1, 2], decode=lambda _: "fragment", dialogue_ids=["axes-wh"])
        self.assertEqual([r["error_code"] for r in scores["rows"]], ["incomplete_model_output"] * 2)
        self.assertEqual(scores["rows"][1]["allowed_batches"], [[call("clarify_reference", kind="answer")]])

    def test_order_and_normalized_duplicate_check(self):
        with self.assertRaises(ValueError):
            evaluate(lambda _: "", dialogue_ids=["cancel-debug", "cancel-debug"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train-a.jsonl"
            path.write_text('{"question":"An unrelated question."}\n')
            self.assertEqual(check_open_overlap(path.parent)["exact_normalized_overlaps"], 0)
            path.write_text('{"question":"PLEASE BOOK A WINDOW SEAT ON THE OVERNIGHT TRAIN TO LJUBLJANA!"}\n')
            with self.assertRaisesRegex(ValueError, "Existing question"):
                check_open_overlap(path.parent)
