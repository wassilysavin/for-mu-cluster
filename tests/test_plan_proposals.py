import unittest

from data_tools.common import registry, session
from diagnostics.plan_proposals import PlanProposer
from evaluation.functiongemma import decodeCalls, encodeCalls, functionBatchStopToken
from evaluation.schema import canonical
from evaluation.session import applyModelOutput, recordProviderFailure


def call(name, **args):
    return {"name": name, "arguments": args}


class PlanProposalsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = registry()
        cls.purpose = call("explain_purpose", subject="BIDS.basepath")
        cls.usage = call("explain_code_usage", subject="BIDS.basepath")
        cls.train = [
            {"split": "train", "question": "auroraseed", "calls": [cls.purpose]},
            {"split": "train", "question": "zephyrseed", "calls": [cls.usage]},
        ]
        cls.proposer = PlanProposer(cls.registry, cls.train)

    def setUp(self):
        self.before = session(self.registry, "plan-proposal-test")

    def proposals(self, question, mode, k=8, **kwargs):
        before = canonical(self.before)
        options = self.proposer.propose(question, self.before, mode=mode, k=k, **kwargs)
        self.assertEqual(before, canonical(self.before))
        outputs = [encodeCalls(batch) for batch in options]
        self.assertEqual(len(set(outputs)), len(outputs))
        self.assertLessEqual(len(options), k)
        for batch, output in zip(options, outputs):
            self.assertTrue(output.endswith(functionBatchStopToken))
            self.assertEqual(decodeCalls(output), batch)
            resolved = applyModelOutput(self.registry, self.before, question, output)
            self.assertEqual(resolved["exchanges"][-1]["outcome"], "committed")
        return options

    def commit(self, question, batch):
        self.before = applyModelOutput(self.registry, self.before, question, encodeCalls(batch))
        self.assertEqual(self.before["exchanges"][-1]["outcome"], "committed")

    def test_combine_unseen_ordered_program_from_training_atoms(self):
        for query, answer in [("auroraseed then zephyrseed", [self.purpose, self.usage]),
                              ("zephyrseed then auroraseed", [self.usage, self.purpose])]:
            self.assertNotIn(answer, self.proposals(query, "B"))
            self.assertIn(answer, self.proposals(query, "C"))

    def test_keep_complete_greedy_and_bound_slots(self):
        for mode in ("B", "C"):
            self.assertEqual(self.proposals("auroraseed", mode, k=1, greedy=encodeCalls([self.usage])),
                             [[self.usage]])
            for bad in ([{"name": 9}], "unfinished", [call("repeat_answer", target="t99.c8")]):
                self.assertIn([self.purpose], self.proposals("auroraseed", mode, greedy=bad))

    def test_compose_real_references_using_clause_specific_ordinals(self):
        self.commit("First visible subject", [self.purpose])
        self.commit("Second visible subject", [self.usage])
        recent = call("repeat_answer", target="t2.c1")
        old = call("repeat_answer", target="t1.c1")
        question = "Repeat the answer from my second request, then repeat the answer from my first request"
        self.assertIn([recent, old], self.proposals(question, "C"))
        options = self.proposals("Repeat the answer from my second request", "B", greedy=[old])
        self.assertEqual(options[0], [old])
        self.assertIn([recent], options)
        # A visible exchange ID still has the wrong type for repeat_answer.
        bad = call("repeat_answer", target="e1")
        options = self.proposals("Repeat the answer", "B", greedy=[bad])
        self.assertNotIn([bad], options)

    def test_stateful_retry_is_a_complete_program(self):
        self.before = recordProviderFailure(self.registry, self.before, "auroraseed")
        retry = call("retry_exchange", target="e1")
        for mode in ("B", "C"):
            options = self.proposals("Retry my failed request", mode, greedy=[retry])
            self.assertIn([retry, self.purpose], options)
            self.assertNotIn([retry], options)

    def test_fill_actual_pending_then_change_named_argument(self):
        self.commit("Leave the subject open", [call("explain_purpose", _clarify=True)])
        expected = [call("explain_purpose", subject="BIDS.basepath", _resolve="t1.p1")]
        self.assertIn(expected, self.proposals("auroraseed", "B"))
        self.commit("That subject", expected)
        expected = [call("change_explain_purpose", target="t2.c1", changes={"subject": "TR"})]
        self.assertIn(expected, self.proposals("change to TR", "B", k=16))

    def test_reject_explicit_non_train_and_honor_bounded_request(self):
        with self.assertRaises(ValueError):
            PlanProposer(self.registry, [dict(self.train[0], split="dev")])
        for opts in (dict(mode="A", k=1), dict(mode="C", k=0)):
            with self.assertRaises(ValueError):
                self.proposer.propose("auroraseed", self.before, **opts)


if __name__ == "__main__":
    unittest.main()
