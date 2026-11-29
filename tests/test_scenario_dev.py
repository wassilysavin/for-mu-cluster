"""Check held-out scenario lineage and the actual-history oracle with no GPU."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_tools.transfer_split import normalize
from evaluation import api
from evaluation.history_train import renderPrompt
from training import scenario_dev as dev


class ScenarioDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = dev.load_panel()
        cls.core = api()
        cls.harness = dev.make_harness(cls.core)
        cls.groups = defaultdict(list)
        for row in cls.panel.plan:
            if row["cohort"] == "supported":
                cls.groups[row["dialogue_id"]].append(row)

    def test_distinct_held_out_pairs_and_visible_prefixes(self):
        shown, targets, pairs = set(), set(), set()
        for rows in self.groups.values():
            words = tuple(normalize(row["question"]) for row in rows)
            primary, = [row["turn_index"] for row in rows if row["primary"]]
            shown.add(words)
            targets.add(words[:primary])
            pairs.add(rows[0]["pair_key"])
        self.assertEqual((len(self.groups), len(shown), len(targets), len(pairs)), (1024,) * 4)
        self.assertTrue(all(int(key[:2], 16) % 4 == 0 for key in pairs))
        self.assertEqual(Counter(rows[0]["design_family"] for rows in self.groups.values()),
                         dict.fromkeys(dev.SEMANTIC_FAMILIES, 64))
        self.assertEqual(len({r["question"] for r in self.panel.plan if r["cohort"] == "outside_scope"}), 128)
        self.assertEqual(len(self.panel.plan), 3712)

    def _initial(self, row):
        return self.harness.initial(self.panel.registry, row)

    def _reply(self, state, row, batch=None):
        resolved = self.harness.resolve(row, state)
        program = batch if batch is not None else resolved["allowed_batches"][0]
        return self.core.applyModelOutput(self.panel.registry, state, resolved["question"],
                                          self.core.encodeCalls(program))

    def test_missing_fourth_exchange_answer_stays_missing_after_fifth_succeeds(self):
        rows = next(rows for rows in self.groups.values() if rows[-1]["design_family"] == "exchange_four")
        state = self._initial(rows[0])
        self.assertEqual(state["session_id"], "local-session")
        self.assertNotIn("sdv1-", renderPrompt(self.panel.registry, self.core, state, rows[0]["question"]))
        for i, row in enumerate(rows[:-1], 1):
            invalid = [{"name": "unrecognised", "arguments": {}}] if i == 4 else None
            state = self._reply(state, row, invalid)
        self.assertEqual(state["exchanges"][3]["outcome"], "error")
        self.assertEqual(state["exchanges"][4]["semantic_turn_id"], "t4")
        resolved = self.harness.resolve(rows[-1], state)
        self.assertEqual(resolved["allowed_batches"], [[{"name": "clarify_reference", "arguments": {"kind": "answer"}}]])
        wrong = self._reply(state, rows[-1], [{"name": "repeat_answer", "arguments": {"target": "t4.c1"}}])
        grade = self.harness.grade(self.panel.registry, rows[-1], state, wrong, resolved)
        self.assertEqual((grade["success"], grade["critical_status"]), (False, "detected"))

    def test_implicit_reference_tracks_cardinality_of_actual_displayed_science(self):
        rows = next(rows for rows in self.groups.values() if rows[-1]["policy"]["kind"] == "natural_ambiguous")
        state = self._initial(rows[0])
        last = rows[-1]
        self.assertEqual(self.harness.resolve(last, state)["branch"], "no_answers")
        one = self._reply(state, rows[0], rows[0]["policy"]["calls"][:1])
        resolved = self.harness.resolve(last, one)
        self.assertEqual(resolved["branch"], "one_distinct_answer")
        for batch in resolved["allowed_batches"]:
            after = self._reply(one, last, batch)
            self.assertTrue(self.harness.grade(self.panel.registry, last, one, after, resolved)["success"])
        two = self._reply(state, rows[0])
        self.assertEqual(self.harness.resolve(last, two)["branch"], "multiple_answers")

    def test_wrong_same_function_pending_is_not_resolved_by_position(self):
        rows = next(rows for rows in self.groups.values() if rows[-1]["policy"]["kind"] == "pending_resolve")
        state = self._initial(rows[0])
        target = rows[-1]["policy"]["target_exchange"]
        subject = rows[-1]["policy"]["expected_subject"]
        other = "normalize" if subject != "normalize" else "hrf.use_from_file"
        for number, row in enumerate(rows[:-1], 1):
            wrong = None
            if number == target:
                wrong = [{"name": "explain_boolean_effect", "arguments": {
                    "subject": other, "_clarify": True, "_missing": ["value"]}}]
            state = self._reply(state, row, wrong)
        self.assertEqual(state["semantic"]["pending"][0]["known"]["subject"], other)
        resolution = self.harness.resolve(rows[-1], state)
        self.assertEqual(resolution["branch"], "absent")
        after = self._reply(state, rows[-1])
        self.assertEqual(after["semantic"]["pending"], state["semantic"]["pending"])
        self.assertTrue(self.harness.grade(self.panel.registry, rows[-1], state, after, resolution)["success"])

    def test_fixed_denominators_keep_missing_and_unresolved(self):
        data = self.panel.plan
        primary = next(row for row in data if row["primary"])
        one = {"case_id": primary["case_id"], "bundle_sha256": self.panel.bundleHash,
               "success": False, "critical_status": "review_required"}
        summary = dev.summarize_panel(self.panel, [one])
        for key in ("primary", "whole_dialogues"):
            self.assertEqual(summary[key], {"planned": 1024, "passed": 0, "accuracy": 0})
        self.assertEqual(summary["supported"]["planned"], 3584)
        self.assertEqual(summary["outside_scope"]["planned"], 128)
        self.assertEqual((summary["missing"], summary["critical_review_required"]), (3711, 1))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            dev.primary_outcomes(self.panel, [one, one])

    def test_tampered_or_wrong_bundle_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dev.json"
            path.write_bytes(dev.ASSET.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Unexpected scenario DEV"):
                dev.load_panel(dev.REGISTRY, path)
        with self.assertRaisesRegex(ValueError, "Wrong DEV binding"):
            dev.summarize_panel(self.panel, [{"case_id": self.panel.plan[0]["case_id"], "bundle_sha256": "old",
                                             "success": True, "critical_status": "none_observed"}])


if __name__ == "__main__":
    unittest.main()
