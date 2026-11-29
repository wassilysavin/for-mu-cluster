"""Check primary error types against the evidence available in a replayed turn."""

import unittest

from diagnostics.history_probe_errors import LABELS, classify, evidence
from evaluation.functiongemma import encodeCalls


def call(name, **args):
    return {"name": name, "arguments": args}


def failed(actual, *allowed, code="invalid_arguments"):
    return {
        "critical_status": "none_observed", "success": False, "failure_category": "execution_error",
        "expected_model_call_batches": list(allowed),
        "after": {"exchanges": [{"outcome": "error", "error_code": code}]},
        "generation": {"complete": True, "raw_text": encodeCalls(actual)},
    }


class HistoryProbeErrorTests(unittest.TestCase):
    def test_frozen_verdict_takes_priority_and_review_is_never_classified(self):
        obs = failed([call("anything")], [call("elsewhere")])
        for category in ["wrong_reference", "omitted_reference", "history_integrity"]:
            row = dict(obs, critical_status="detected", critical_category=category)
            self.assertEqual(classify(row), category)
        self.assertEqual(classify(dict(obs, failure_category="unnecessary_clarification")),
                         "unnecessary_clarification")
        for row in [dict(obs, success=True), dict(obs, critical_status="review_required")]:
            with self.assertRaisesRegex(ValueError, "unresolved review"):
                classify(row)

    def test_stop_parser_and_specific_execution_errors_remain_distinct(self):
        batch = [call("describe_result_backup", overwrite=False)]
        obs = failed(batch, batch)
        for code, label in [("unknown_reference", "invalid_reference"), ("unknown_function", "unknown_function"),
                            ("contract_not_implemented", "contract_not_implemented"),
                            ("conflicting_actions", "conflicting_actions"),
                            ("incomplete_model_output", "incomplete_output")]:
            self.assertEqual(classify(failed(batch, batch, code=code)), label)
        for complete, label in [(True, "malformed_output"), (False, "incomplete_output")]:
            self.assertEqual(classify(dict(obs, generation={"complete": complete, "raw_text": "broken"})), label)
        with self.assertRaisesRegex(ValueError, "provider failure"):
            classify(dict(obs, generation={"error": "context_overflow"}))

    def test_shared_typing_preserves_alternatives_order_and_mixed_differences(self):
        purpose = call("explain_purpose", subject="TR")
        units = call("get_units", subject="TR")
        quote = call("repeat_answer", target="t1.c1")
        wrong_subject = call("get_units", subject="typo")
        for actual, allowed, label in [
            ([units], [[purpose]], "wrong_function"),
            ([units], [[quote]], "wrong_history_operation"),
            ([quote], [[call("repeat_answer", target="t1.c2")]], "reference_arguments"),
            ([wrong_subject], [[purpose], [units]], "wrong_subject"),
            ([wrong_subject], [[units], [call("get_units", subject="width")]], "wrong_subject"),
            ([call("describe_result_backup", overwrite=True)], [[call("describe_result_backup", overwrite=False)]],
             "condition_arguments"),
            ([call("change_explain_purpose", target="t1.c1", changes={"subject": "TR"})],
             [[call("change_explain_purpose", target="t1.c1", changes={"subject": "height"})]], "wrong_subject"),
            ([call("example", value=False)], [[call("example", value=0)]], "other_arguments"),
            ([units], [[purpose, units]], "missing_call"),
            ([units, purpose], [[units]], "extra_call"),
            ([units, purpose], [[purpose, units]], "call_order"),
            ([call("example", subject="width", overwrite=True)],
             [[call("example", subject="height", overwrite=False)]], "mixed_program_differences"),
            ([call("example", subject="width", overwrite=True)],
             [[call("example", subject="height", overwrite=True)], [call("example", subject="width", overwrite=False)]],
             "ambiguous_program_alignment"),
            ([units], [[units, units]], "ambiguous_program_alignment"),
        ]:
            with self.subTest(label=label):
                self.assertIn(label, LABELS)
                self.assertEqual(classify(failed(actual, *allowed)), label)

    def test_examples_show_saved_references_field_values_and_runtime_stop(self):
        units = call("get_units", subject="TR")
        obs = failed([call("get_units", subject="width")], [units])
        explanation = evidence(obs)
        self.assertIn("arguments.subject", explanation)
        self.assertIn('ожид. "TR", получено "width"', explanation)
        self.assertIn("retry_exchange", evidence(failed([units], [call("retry_exchange", target="e1")])))
        wrong = dict(obs, critical_status="detected", critical_category="wrong_reference",
                     expected_reference_alternatives=[["e1"], ["t1.c1"]], selected_reference_targets=["e2"])
        self.assertIn('выбраны ["e2"]', evidence(wrong))
        self.assertIn('[["e1"],["t1.c1"]]', evidence(wrong))
        truncated = dict(obs, generation={**obs["generation"], "complete": False, "finish_reason": "length"})
        self.assertIn('"length"', evidence(truncated))
        self.assertIn("contract_not_implemented", evidence(failed([units], [units], code="contract_not_implemented")))

    def test_evidence_for_ties_never_names_a_single_expected_answer(self):
        actual = [call("get_units", subject="X" * 500)]
        options = [[call("get_units", subject=name)] for name in ("width", "height")]
        text = evidence(failed(actual, *options))
        self.assertIn("неоднозначно", text)
        self.assertNotIn("width", text)
        self.assertNotIn("height", text)
        self.assertLess(len(text), 160)


if __name__ == "__main__":
    unittest.main()
