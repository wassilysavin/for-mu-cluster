import unittest
from unittest.mock import Mock, patch

from data_tools.common import registry, render, session
from diagnostics.native_plan_scores import native_score_steps
from diagnostics.plan_proposals import PlanProposer
from evaluation.functiongemma import decodeCalls, encodeCalls
from evaluation.session import applyModelOutput
from plan_choice import Decision, SCORE_STEPS, TOP_K
from week_train import load_tokenizer


class PlanIntegrationTest(unittest.TestCase):
    def test_pinned_tokenizer_ranks_reproducible_executable_programs(self):
        source = registry()
        proposer = PlanProposer.from_train(source)
        tokenizer = load_tokenizer()
        before = session(source, "cpu-plan-integration")
        question = "What units does TR use? Then explain the purpose of BIDS.basepath."
        prompt = render(source, before, question)
        view = {"prompt": prompt, "question": question, "state": before}
        greedy = [{"name": "get_units", "arguments": {"subject": "TR"}}]
        text = encodeCalls(greedy)
        generate = Mock(return_value={"raw_text": text, "complete": True,
                                      "raw_ids": tokenizer.encode(text, add_special_tokens=False).ids})

        def score(runtime, prompt_ids, paths, *, max_steps):
            self.assertEqual(prompt_ids, tokenizer.encode(prompt, add_special_tokens=False).ids)
            steps = native_score_steps(paths)
            self.assertLessEqual(steps, max_steps)
            return {"scores": list(range(-len(paths), 0)), "winner": len(paths) - 1, "steps": steps}

        with patch("diagnostics.native_plan_scores.score_native_plans", side_effect=score) as model_score:
            for arm in ("B", "C"):
                decision = Decision(None, generate, tokenizer, proposer)
                result, trace = decision.predict(arm, view)
                self.assertEqual(decision.predict(arm, view), (result, trace))
                self.assertEqual(trace["ranked"][0], greedy)
                self.assertGreater(len(trace["ranked"]), 1)
                self.assertLessEqual(len(trace["ranked"]), TOP_K)
                if arm == "C":
                    self.assertTrue(any(len(batch) > 1 for batch in trace["ranked"]))
                actual_ids = model_score.call_args.args[2]
                for batch, ids in zip(trace["ranked"], actual_ids, strict=True):
                    self.assertEqual(ids[-1], 50)
                    self.assertEqual(decodeCalls(tokenizer.decode(ids, skip_special_tokens=False)), batch)
                self.assertEqual(trace["score_steps"], native_score_steps(actual_ids))
                self.assertLessEqual(trace["score_steps"], SCORE_STEPS)
                self.assertEqual(decodeCalls(result), trace["ranked"][-1])
                state = applyModelOutput(source, before, question, result)
                self.assertEqual(state["exchanges"][-1]["outcome"], "committed")
        self.assertEqual(generate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
