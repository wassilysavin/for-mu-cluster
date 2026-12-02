import contextlib
from copy import deepcopy
from io import StringIO
import unittest

from diagnostics.scenario_failures import ARMS, print_summary, summarize, turn_record


def record(root, turn, primary, status="pass", reason=None, critical=None):
    standalone = root is None
    return {
        "case_id": f"{root or 'outside'}-{turn}", "dialogue_id": root, "turn_index": turn,
        "design": "outside_scope" if standalone else root, "primary": primary, "status": status,
        "reason": reason, "critical_status": critical or ("review_required" if status == "review" else "none_observed"),
        "error_code": None, "missing_function_call": "none", "prompt_sha256": "abc",
        "expected_refs": [[]], "selected_refs": [],
    }


def fixture():
    coverage = {
        "a": dict(design="a", missing_anchor=True, primary_turn=2, deep_primary=False),
        "b": dict(design="b", missing_anchor=False, primary_turn=1, deep_primary=False),
    }
    clean = [record("a", 1, False), record("a", 2, True), record("a", 3, False),
             record("b", 1, True), record("b", 2, False), record(None, 1, False)]
    arms = {name: deepcopy(clean) for name in ARMS}
    new = arms["new"]
    new[0] = record("a", 1, False, "review", "semantic_unresolved")
    new[1] = dict(record("a", 2, True, "failure", "omitted_reference", "detected"), prompt_sha256="changed")
    new[4] = record("b", 2, False, "review", "semantic_unresolved")
    new[5] = record(None, 1, False, "failure", "incomplete_output")
    arms["weekly-full"][3] = record("b", 1, True, "failure", "incomplete_output")
    return arms, coverage


class FirstFailures(unittest.TestCase):
    def test_dialogue_units_and_unresolved_positions(self):
        arms, coverage = fixture()
        r = summarize(arms, coverage)
        m = r["models"]["new"]
        self.assertEqual((m["roots"], m["whole_pass"], m["primary_pass"]), (2, 0, 1))
        self.assertEqual(m["first_nonpass"], {"review": 2})
        self.assertEqual(m["first_failure_reasons"], {"omitted_reference": 1})
        self.assertEqual((m["prior_review_before_first_failure"], m["only_reviews"]), (1, 1))
        self.assertEqual(m["first_failure_positions"], {2: 1})
        self.assertEqual((m["later_pass"], m["later_eligible"]), (1, 1))
        self.assertEqual(m["outside"], {"failure": 1})
        self.assertEqual(m["all_turn_critical_status"], {"review_required": 2, "detected": 1, "none_observed": 3})

    def test_groups_align_pairs_by_id_and_flags_refer_to_replayed_target(self):
        arms, coverage = fixture()
        arms["new"].reverse()
        r = summarize(arms, coverage)
        pair = r["overall"]["paired"]["new minus weekly-full"]
        self.assertEqual(pair["primary"], {"gains": 1, "losses": 1})
        self.assertEqual(pair["whole"], {"gains": 0, "losses": 1})
        self.assertEqual(r["groups"]["early + missing"], r["families"]["a"])
        self.assertEqual(r["families"]["a"]["first_failure_reasons"]["new"], {"omitted_reference": 1})
        self.assertEqual(r["groups"]["late + covered"]["roots"], 0)
        flag, = r["new_primary_flags"]
        self.assertEqual((flag["case_id"], flag["first_nonpass"], flag["prior_primary_status"]), ("a-2", "review", "pass"))
        self.assertFalse(flag["same_prompt"])
        self.assertEqual(flag["first_failure_case"], "a-2")
        stream = StringIO()
        with contextlib.redirect_stdout(stream):
            print_summary(r, families=True)
        self.assertIn("a-2", stream.getvalue())

    def test_actual_first_failure_retained_when_more_follow_and_end_is_not_recovery(self):
        arms, coverage = fixture()
        new = arms["new"]
        new[0] = record("a", 1, False, "failure", "unknown_function")
        new[2] = record("a", 3, False, "review", "semantic_unresolved")
        new[4] = record("b", 2, False, "failure", "wrong_subject")
        r = summarize(arms, coverage)
        m = r["models"]["new"]
        self.assertEqual(m["first_failure_reasons"], {"unknown_function": 1, "wrong_subject": 1})
        self.assertEqual(m["prior_review_before_first_failure"], 0)
        self.assertEqual(m["first_nonpass"], {"failure": 2})
        self.assertEqual((m["later_pass"], m["later_eligible"]), (0, 1))
        self.assertEqual(r["new_primary_flags"][0]["first_failure_case"], "a-1")

    def test_repeated_unpaired_and_gapped_inputs_rejected(self):
        arms, coverage = fixture()
        for candidate in (arms["new"] + arms["new"][:1], arms["new"][1:], arms["new"][:-1]):
            with self.subTest(count=len(candidate)), self.assertRaises(ValueError):
                summarize(dict(arms, new=candidate), coverage)

    def test_actual_alternatives_and_provider_overflow(self):
        row = dict(case_id="id", dialogue_id="d", turn_index=1, design_family="two", primary=True)
        obs = dict(case_id="id", critical_status="none_observed", success=False, failure_category="execution_error",
                   generation={"error": "context_overflow"}, after={"exchanges": [{"error_code": "context_overflow"}]},
                   expected_model_call_batches=[[{"name": "new_tool"}], [{"name": "repeat_answer"}]],
                   expected_reference_alternatives=[[]], selected_reference_targets=[], prompt_sha256="hash")
        reduced = turn_record(row, obs, {"new_tool"})
        self.assertEqual((reduced["status"], reduced["reason"], reduced["missing_function_call"]),
                         ("failure", "context_overflow", "optional"))
        with self.assertRaisesRegex(ValueError, "Infrastructure failure"):
            turn_record(row, dict(obs, generation={"error": "inference_failed"}))


if __name__ == "__main__":
    unittest.main()
