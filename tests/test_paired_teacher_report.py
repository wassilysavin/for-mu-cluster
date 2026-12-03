import unittest

from diagnostics.paired_teacher_report import compact_outcome, summarize


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


def outcome(success=False, critical="none_observed", category=None, generation=None, **options):
    score = {"success": success, "critical_status": critical, "critical_category": category,
             "generation": generation or {}}
    return compact_outcome(score, **{"calls": None, "allowed_batches": [], **options})


class PairedTeacherReportTests(unittest.TestCase):
    def test_address_and_nonsource_arguments_preserve_json_types(self):
        wanted = [call("change_x", target="t1.c1", changes={"value": False})]
        actual = [call("change_x", target="t2.c1", changes={"value": 0})]
        result = outcome(calls=actual, allowed_batches=[wanted], error_code="invalid_arguments")
        self.assertEqual(result["signals"], ["arguments", "history_address"])
        self.assertEqual(result["error_code"], "invalid_arguments")

    def test_unique_function_count_and_order_differences(self):
        first, second = call("first"), call("second")
        for actual, expected, signal in [
                ([first], [second], "function"), ([first], [first, second], "missing_call"),
                ([first, second], [first], "extra_call"), ([second, first], [first, second], "call_order")]:
            with self.subTest(signal=signal):
                self.assertEqual(outcome(calls=actual, allowed_batches=[expected])["signals"], [signal])

    def test_equal_cost_alternatives_and_tied_alignments_do_not_invent_error_types(self):
        actual = [call("choose", subject="width", target="t1.c1")]
        candidates = [[call("choose", subject="height", target="t1.c1")],
                      [call("choose", subject="width", target="t2.c1")]]
        for allowed in (candidates, list(reversed(candidates)), [[*actual, *actual]]):
            with self.subTest(allowed=allowed):
                self.assertEqual(outcome(calls=actual, allowed_batches=allowed)["signals"], ["ambiguous_alignment"])
        confirmed = outcome(critical="detected", category="wrong_reference", calls=actual,
                            allowed_batches=candidates)
        self.assertEqual(confirmed["signals"], ["ambiguous_alignment", "history_address"])

    def test_reviews_success_and_transport_have_distinct_attribution(self):
        self.assertEqual(outcome(critical="review_required", error_code="invalid_arguments")["signals"], [])
        self.assertEqual(outcome(success=True)["signals"], [])
        failed = outcome(error_code="incomplete_qwen_output")
        self.assertEqual(failed["signals"], ["program_unavailable"])
        self.assertEqual(failed["error_code"], "incomplete_qwen_output")
        with self.assertRaises(ValueError):
            outcome(success=True, critical="detected")

    def test_format_token_limit_and_context_failures_remain_distinct_from_tool_execution(self):
        def observed(stop, transport, error, *, complete=False):
            return outcome(generation={"complete": complete, "finish_reason": stop},
                           transport_error=transport, error_code=error)
        qwen = [observed("eos", "invalid_qwen_output", "incomplete_model_output"),
                observed("length", "incomplete_qwen_output", "incomplete_model_output"),
                observed("context_overflow", "context_overflow", "context_overflow"),
                observed("eos", None, "invalid_arguments", complete=True)]
        passed = outcome(success=True, generation={"complete": True, "finish_reason": "complete_batch"})
        plan = [{"case_id": str(i), "cohort": "supported", "design_family": "repeat", "primary": True,
                 "bootstrap_family_id": "repeat", "panel": "closed_loop", "dialogue_id": f"r{i}"}
                for i in range(len(qwen))]
        scores = summarize(plan, [{"case_id": str(i), "new": passed, "qwen": o} for i, o in enumerate(qwen)])
        totals = scores["cohorts"]["primary"]["models"]["qwen"]
        self.assertEqual(totals["transport_failures"], {"invalid_format": 1, "output_token_limit": 1,
                                                    "context_overflow": 1})
        self.assertEqual(totals["generation_stops"], {"eos": 2, "length": 1, "context_overflow": 1})
        self.assertEqual(totals["execution_codes"]["incomplete_model_output"], 2)
        self.assertEqual(observed("length", None, "incomplete_model_output")["transport_failure"], "output_token_limit")
        self.assertEqual(observed("complete_batch", None, "invalid_model_output", complete=True)["transport_failure"],
                         "invalid_format")
        self.assertIsNone(passed["transport_failure"])

    def test_primary_interval_resamples_entire_designs_and_excludes_other_turns(self):
        good, bad = outcome(success=True), outcome()
        plan, pairs = [], []
        for i in range(34):
            primary = i <= 3
            family = "correct" if i == 0 else "wrong"
            plan.append({"case_id": str(i), "primary": primary, "cohort": "supported", "dialogue_id": f"root-{i}",
                         "panel": "closed_loop", "design_family": family, "bootstrap_family_id": family})
            gain = i == 0 or not primary
            pairs.append({"case_id": str(i), "new": bad if gain else good, "qwen": good if gain else bad})
        primary = summarize(plan, reversed(pairs))["primary_family_comparison"]
        self.assertEqual(primary["by_design_family"], {"correct": {"n": 1, "gains": 1, "losses": 0},
                                                    "wrong": {"n": 3, "gains": 0, "losses": 3}})
        interval = primary["family_bootstrap_95"]
        self.assertEqual((primary["delta"], interval["lower"], interval["upper"]), (-0.5, -1.0, 1.0))
        self.assertEqual((interval["families"], interval["replicates"], interval["seed"]), (2, 10000, 1729))
        plan[1]["dialogue_id"] = plan[0]["dialogue_id"]
        with self.assertRaisesRegex(ValueError, "designated primary"):
            summarize(plan, pairs)

    def test_shared_automatic_failures_count_only_decoded_programs_and_common_signals(self):
        wanted = [[call("read", target="t1.c1", value=False)]]
        def incorrect(name="read", **fields):
            return outcome(calls=[call(name, **fields)], allowed_batches=wanted)
        first = incorrect(target="t2.c1", value=0)
        reordered_fields = incorrect(value=0, target="t2.c1")
        other = incorrect(value=False, target="t3.c1")
        wrong_name = incorrect(name="select", value=True)
        missing, review = outcome(), outcome(critical="review_required")
        pairs = [(first, reordered_fields), (first, other), (wrong_name, wrong_name),
                 (missing, missing), (missing, first), (review, review), (review, first)]
        plan = [{"case_id": str(i), "cohort": "supported", "primary": True, "design_family": "repeat",
                 "dialogue_id": f"root-{i}", "bootstrap_family_id": "repeat", "panel": "closed_loop"}
                for i in range(len(pairs))]
        counts = summarize(plan, [{"case_id": str(i), "new": left, "qwen": right}
                                  for i, (left, right) in enumerate(pairs)])["all_turns"]
        self.assertEqual((counts["both_nonpass"], counts["both_auto_fail"], counts["same_failed_programs"]),
                         (7, 5, 2))
        self.assertEqual(counts["common_failure_signals"], {"arguments": 1, "history_address": 2, "function": 1})

    def test_paired_denominators_include_both_directions_and_the_entire_review_matrix(self):
        good = outcome(success=True)
        wrong = outcome(calls=[call("u")], allowed_batches=[[call("v")]])
        address = outcome(critical="detected", category="wrong_reference",
                          calls=[call("r", target="t3.c1")], allowed_batches=[[call("r", target="t1.c1")]])
        review = outcome(critical="review_required")
        outcomes = [(good, good), (wrong, good), (review, good), (good, address),
                    (good, review), (wrong, address), (review, review)]
        plan = [{"case_id": str(i), "cohort": "outside_scope" if i == 6 else "supported",
                 "primary": i in (0, 3), "design_family": "repeat" if i < 6 else "outside_scope",
                 "dialogue_id": f"root-{i}", "bootstrap_family_id": "repeat", "panel": "closed_loop"}
                for i in range(len(outcomes))]
        pairs = [{"case_id": str(i), "new": left, "qwen": right} for i, (left, right) in enumerate(outcomes)]
        report = summarize(plan, reversed(pairs))
        total = report["all_turns"]
        self.assertEqual((total["planned"], total["both_pass"], total["gains"], total["losses"],
                          total["both_nonpass"]), (7, 1, 2, 2, 2))
        self.assertEqual(total["auto_fail_to_pass"], 1)
        self.assertEqual(total["pass_to_auto_fail"], 1)
        self.assertEqual(total["fixed_failure_signals"], {"function": 1})
        self.assertEqual(total["introduced_failure_signals"], {"history_address": 1})
        self.assertEqual(total["new_by_qwen_status"]["review"]["review"], 1)
        self.assertEqual(total["new_qwen_critical_flags"], 2)
        self.assertEqual(total["models"]["qwen"]["critical_detected"], 2)
        self.assertEqual(total["models"]["qwen"]["unresolved"], 2)
        self.assertEqual(report["cohorts"]["primary"]["planned"], 2)
        self.assertEqual(report["cohorts"]["outside_scope"]["planned"], 1)
        self.assertEqual(report["by_design"]["repeat"]["planned"], 6)
        for invalid_plan, invalid_records in ((plan, pairs[:-1]), (plan, [*pairs, pairs[0]]),
                                             (plan, [{**pairs[0], "case_id": "unexpected"}, *pairs[1:]]),
                                             ([*plan, plan[0]], pairs)):
            with self.assertRaises(ValueError):
                summarize(invalid_plan, invalid_records)


if __name__ == "__main__":
    unittest.main()
