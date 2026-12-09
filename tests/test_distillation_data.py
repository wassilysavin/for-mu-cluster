from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from data_tools.transfer_split import normalize
from distillation import author, data, scoring
from eval_tools.io import digest
from evaluation import api
from evaluation.history_train import renderPrompt
from reference_model import adapt_prompt
from training import scenario_dev


class DistillationDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = data.load_inputs()
        cls.panel = cls.inputs.panel
        cls.registry = cls.inputs.registry
        cls.core = api()
        cls.harness = scenario_dev.make_harness(cls.core)

    def generation(self, calls):
        return {"raw_text": self.core.encodeCalls(calls), "complete": True,
                "raw_ids": [7, 9], "finish_reason": "eos"}

    def test_new_dev_is_frozen_complete_and_has_distinct_scientific_pairs(self):
        self.assertEqual(len(self.inputs.roots), 4044)
        self.assertEqual(data.check_panel(self.panel)["functions"], 97)
        roots = {}
        for row in self.panel.plan:
            if row["dialogue_id"]:
                roots.setdefault(row["dialogue_id"], []).append(row)
        self.assertEqual(len(roots), 1024)
        pairs = {rows[0]["pair_key"] for rows in roots.values()}
        prior = scenario_dev.load_panel()
        self.assertFalse(pairs.intersection(row["pair_key"] for row in prior.plan if "pair_key" in row))
        old_inputs = {tuple(normalize(row["question"]) for row in rows)
                      for rows in self._dialogues(prior).values()}
        self.assertFalse(old_inputs.intersection(tuple(normalize(row["question"]) for row in rows)
                                               for rows in roots.values()))
        self.assertEqual(Counter(rows[0]["design_family"] for rows in roots.values()),
                         dict.fromkeys(author.DESIGNS, 64))

    @staticmethod
    def _dialogues(panel):
        groups = {}
        for row in panel.plan:
            if row["dialogue_id"]:
                groups.setdefault(row["dialogue_id"], []).append(row)
        return groups

    def test_reauthoring_matches_the_frozen_artifact_and_all_public_exclusions(self):
        generated = author.build()
        encoded = (json.dumps(generated, ensure_ascii=False, indent=2) + "\n").encode()
        self.assertEqual(digest(encoded), data.DEV_SHA256)
        forbidden = generated["provenance"]["excluded_source_artifacts"]
        self.assertEqual(len(forbidden), 22)
        self.assertTrue(all("test" not in row["path"].lower() for row in forbidden))
        self.assertFalse(generated["provenance"]["scientific_review_independent"])

    def test_native_teacher_conversion_uses_full_actual_history_without_native_token_assumptions(self):
        root = self.inputs.roots[0]
        stream = data.trajectory(root, self.registry)
        first = next(stream)
        before = deepcopy(first.before)
        calls = first.resolved["allowed_batches"][0]
        converted = {"raw_text": "<tool_call>original transport</tool_call>", "raw_token_ids": [141, 151645],
                     "native_text": self.core.encodeCalls(calls), "complete": True, "finish_reason": "eos"}
        target = data.target(first, converted, self.registry)
        self.assertEqual(target["calls"], calls)
        self.assertEqual(first.before, before)
        next_frame = stream.send(converted)
        expected = self.core.applyModelOutput(self.registry, before, first.resolved["question"], target["target"])
        self.assertEqual(next_frame.before, expected)
        self.assertNotIn("allowed_batches", json.loads(adapt_prompt(first.prompt)[1]["content"]))

    def test_teacher_cannot_admit_another_prompt_or_a_corrected_unseen_history(self):
        frames = data.trajectory(self.inputs.roots[0], self.registry)
        first = next(frames)
        calls = first.resolved["allowed_batches"][0]
        wrong_input = {**self.generation(calls), "input_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "another question"):
            data.grade(first, wrong_input, self.registry)
        bad = self.generation([{"name": "unrecognized_fixture_tool", "arguments": {}}])
        failed = data.grade(first, bad, self.registry)
        self.assertFalse(failed["admitted"])
        second = frames.send(bad)
        self.assertEqual(second.before["exchanges"][-1]["outcome"], "error")
        correct_teacher_state = self.core.applyModelOutput(self.registry, first.before,
                                                          first.resolved["question"], self.core.encodeCalls(calls))
        self.assertNotEqual(second.before, correct_teacher_state)

    def test_unresolved_and_incomplete_teacher_outputs_never_become_targets(self):
        frames = data.trajectory(self.inputs.roots[0], self.registry)
        first = next(frames)
        review = self.generation([{"name": "get_units", "arguments": {"subject": "TR"}}])
        observation = data.grade(first, review, self.registry)
        self.assertEqual((observation["success"], observation["critical_status"], observation["admitted"]),
                         (False, "review_required", False))
        with self.assertRaisesRegex(ValueError, "failed answer"):
            data.target(first, review, self.registry)
        incomplete = {**self.generation(first.resolved["allowed_batches"][0]), "complete": False,
                      "finish_reason": "length"}
        observation = data.grade(first, incomplete, self.registry)
        self.assertFalse(observation["admitted"])
        self.assertEqual(observation["after"]["exchanges"][-1]["error_code"], "incomplete_model_output")
        with self.assertRaisesRegex(ValueError, "failed answer"):
            data.target(first, incomplete, self.registry)
        second = frames.send(incomplete)
        self.assertEqual(second.before, observation["after"])

    def test_missing_fourth_request_remains_missing_after_a_later_success(self):
        rows = next(rows for rows in self._dialogues(self.panel).values()
                    if rows[-1]["design_family"] == "exchange_four")
        state = self.harness.initial(self.registry, rows[0])
        for index, row in enumerate(rows[:-1], 1):
            resolved = self.harness.resolve(row, state)
            calls = ([{"name": "unrecognized_fixture_tool", "arguments": {}}] if index == 4
                     else resolved["allowed_batches"][0])
            state = self.core.applyModelOutput(self.registry, state, resolved["question"],
                                               self.core.encodeCalls(calls))
        last = rows[-1]
        resolved = self.harness.resolve(last, state)
        frame = data.Frame(state, last, resolved, renderPrompt(self.registry, self.core, state, resolved["question"]))
        self.assertEqual(resolved["allowed_batches"], [[{"name": "clarify_reference", "arguments": {"kind": "answer"}}]])
        wrong = self.generation([{"name": "repeat_answer", "arguments": {"target": "t4.c1"}}])
        grade = data.grade(frame, wrong, self.registry)
        self.assertEqual((grade["admitted"], grade["critical_status"]), (False, "detected"))
        with self.assertRaisesRegex(ValueError, "failed answer"):
            data.target(frame, wrong, self.registry)
        correct = self.generation(resolved["allowed_batches"][0])
        self.assertTrue(data.grade(frame, correct, self.registry)["admitted"])

    def test_program_alternatives_are_admitted_by_complete_answer_and_state(self):
        one = {"name": "get_units", "arguments": {"subject": "TR"}}
        two = {"name": "get_units", "arguments": {"subject": "visual_field_radius"}}
        state = self.core.createSession(self.registry, {"dialogueVersion": 2, "sessionId": "local-session"})
        state = self.core.applyModelOutput(self.registry, state, "What are the units of TR?", self.core.encodeCalls([one]))
        row = {"case_id": "replace-fixture", "family_id": "fixture", "dialogue_id": "fixture", "turn_index": 2,
               "panel": "closed_loop", "cohort": "supported", "reference_eligible": True,
               "question": "Change the units answer to visual_field_radius.",
               "policy": {"kind": "replace", "target_exchange": 1, "part": 1, "calls": [two]}}
        resolved = self.harness.resolve(row, state)
        self.assertEqual(len(resolved["allowed_batches"]), 2)
        frame = data.Frame(state, row, resolved, "fixture")
        calls = resolved["allowed_batches"][-1]
        self.assertEqual(calls[0]["name"], "change_get_units")
        self.assertEqual(data.target(frame, self.generation(calls), self.registry)["calls"], calls)

    def test_common_replay_covers_every_declared_function(self):
        rows = list(data.replay_examples(self.inputs))
        self.assertEqual(len(rows), 4044)
        names = {call["name"] for row, _ in rows for call in row["calls"]}
        self.assertTrue({tool["name"] for tool in self.registry.tools} <= names)


class DistillationScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        full = data.load_panel()
        groups = DistillationDataTests._dialogues(full)
        rows = [row for group in list(groups.values())[:2] for row in group]
        outside = next(row for row in full.plan if row["cohort"] == "outside_scope")
        cls.panel = SimpleNamespace(plan=[*rows, outside], bundleHash=full.bundleHash)

    def records(self):
        return [{**row, "success": True, "critical_status": "none_observed",
                 "bundle_sha256": self.panel.bundleHash} for row in self.panel.plan]

    def test_both_paired_directions_full_dialogues_and_reviews_keep_denominators(self):
        left, right = self.records(), self.records()
        primary = [index for index, row in enumerate(left) if row["primary"]]
        left[primary[0]].update(success=False, critical_status="review_required")
        right[primary[1]].update(success=False, critical_status="detected")
        result = scoring.paired(self.panel, left, right)
        self.assertEqual((result["primary"]["planned"], result["primary"]["gains"], result["primary"]["losses"]), (2, 1, 1))
        self.assertEqual((result["whole_dialogues"]["planned"], result["whole_dialogues"]["gains"],
                          result["whole_dialogues"]["losses"]), (2, 1, 1))
        summary = scoring.summarize(self.panel, left)
        self.assertEqual(summary["primary"]["passed"], 1)
        self.assertEqual(summary["critical_review_required"], 1)
        self.assertEqual(summary["missing"], 0)
        self.assertFalse(result["release_ready"])
        with self.assertRaisesRegex(ValueError, "every planned"):
            scoring.paired(self.panel, left[:-1], right)

    def test_equality_uses_family_blocks_and_rejects_relabelled_cases(self):
        rows = self.records()
        result = scoring.paired(self.panel, rows, deepcopy(rows))
        interval = result["primary"]["family_bootstrap_95"]
        self.assertEqual((interval["lower"], interval["upper"]), (0, 0))
        self.assertEqual(interval["families"], len({r["design_family"] for r in rows if r["primary"]}))
        rows[0]["case_id"] = "unplanned"
        with self.assertRaisesRegex(ValueError, "Unplanned"):
            scoring.paired(self.panel, rows, self.records())

    def test_paired_statistics_bind_optional_metadata_to_the_frozen_plan(self):
        complete = self.records()
        compact = [{key: value for key, value in row.items()
                    if key in ("case_id", "success", "critical_status", "bundle_sha256")}
                   for row in complete]
        result = scoring.paired(self.panel, compact, complete)
        self.assertEqual(result["primary"]["delta"], 0)
        changed = deepcopy(complete)
        changed[0]["bootstrap_family_id"] = "silently-relabelled-block"
        with self.assertRaisesRegex(ValueError, "Changed frozen DEV metadata"):
            scoring.paired(self.panel, changed, complete)


if __name__ == "__main__":
    unittest.main()
