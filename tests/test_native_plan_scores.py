import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from diagnostics.native_plan_scores import (
    PlanScoreBudgetError, encode_native_plan, native_score_steps, score_native_plans,
)


class FixtureTokenizer:
    def __init__(self, encoding):
        self.encoding = encoding

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Native input already contains its special tokens")
        return SimpleNamespace(ids=self.encoding[text])


class PlanTokenTests(unittest.TestCase):
    def test_exact_native_boundary(self):
        tokenizer = FixtureTokenizer({"p": [8, 5], "y": [2, 50], "py": [8, 5, 2, 50]})
        self.assertEqual(encode_native_plan(tokenizer, "p", "y"), ([8, 5], [2, 50]))
        self.assertEqual(encode_native_plan(tokenizer, "p", "y", prompt_ids=[8, 5]), ([8, 5], [2, 50]))
        with self.assertRaisesRegex(ValueError, "boundary"):
            encode_native_plan(tokenizer, "p", "y", prompt_ids=[8])
        tokenizer.encoding["py"] = [8, 9, 50]
        with self.assertRaisesRegex(ValueError, "boundary"):
            encode_native_plan(tokenizer, "p", "y")

    def test_malformed_paths_and_duplicate_proposals(self):
        invalid = [[], [[9]], [[50]], [[8, 50, 50]], [[7, True, 50]], [[262144, 50]], [[4, 50], [4, 50]]]
        for paths in invalid:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                native_score_steps(paths)


class TinyRuntime:
    """CPU causal model with immutable KV and offset assertions at every decode."""

    def __init__(self, torch):
        self.torch = torch
        self.calls = []
        self.flat = False

    def _embed(self, tokens):
        self.calls.append(tuple(tokens))
        return self.torch.tensor(tokens).reshape(1, -1, 1)

    def _layer(self, hidden, layer, offset, past, *, cache):
        assert cache and layer == 0
        length, state = past or (0, 0)
        assert length == offset
        states = []
        for token in hidden.flatten().tolist():
            state = (state * 7 + token) % 61
            states.append(state)
        return self.torch.tensor(states).reshape(1, -1, 1), (length + len(states), state)

    def logits_for(self, state):
        if self.flat:
            return [0.] * 64
        return [float((k * 19 + state * 7) % 31 - 17) / 4 for k in range(64)]

    def _logits(self, hidden):
        return self.torch.tensor(self.logits_for(hidden.item())).reshape(1, 1, -1)

    def reference(self, prompt, completion):
        state = 0
        for token in prompt:
            state = (state * 7 + token) % 61
        score = 0.
        for token in completion:
            logits = self.logits_for(state)
            score += logits[token] - math.log(sum(math.exp(value) for value in logits))
            state = (state * 7 + token) % 61
        return score


class NativeScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def setUp(self):
        self.model = TinyRuntime(self.torch)
        self.enterContext(patch("model.LAYERS", 1))

    def test_scores_equal_independent_full_vocabulary_reference_in_any_candidate_order(self):
        paths = [[9, 15, 11, 50], [8, 50], [9, 15, 50], [9, 18, 12, 50], [9, 18, 13, 50]]
        prompt = [4, 5, 7]
        expected = [self.model.reference(prompt, path) for path in paths]
        steps = native_score_steps(paths)
        result = score_native_plans(self.model, prompt, paths, max_steps=steps)
        for actual, ref in zip(result["scores"], expected, strict=True):
            self.assertAlmostEqual(actual, ref, places=10)
        self.assertEqual(result["winner"], expected.index(max(expected)))
        self.assertEqual(steps, len(self.model.calls))
        self.assertEqual(self.model.calls.count(tuple(prompt)), result["prefills"])
        self.assertEqual(result["prefills"], 1)
        self.assertNotIn((50,), self.model.calls)
        self.assertLess(steps, 1 + sum(len(path) - 1 for path in paths))
        reordered = score_native_plans(self.model, prompt, paths[::-1])
        self.assertEqual(reordered["scores"], result["scores"][::-1])
        self.assertEqual(paths[::-1][reordered["winner"]], paths[result["winner"]])

    def test_budget_rejects_before_model_use_and_counts_restore_work(self):
        # Deep branches below the two retained branch points must be replayed.
        paths = [[1, 50], [2, 3, 50], [2, 4, 9, 10, 50], [2, 4, 9, 11, 50]]
        steps = native_score_steps(paths)
        distinct_prefixes = {tuple(p[:i]) for p in paths for i in range(len(p))}
        self.assertGreater(steps, len(distinct_prefixes))
        with self.assertRaises(PlanScoreBudgetError) as caught:
            score_native_plans(self.model, [4], paths, max_steps=steps - 1)
        self.assertEqual((caught.exception.required_steps, caught.exception.budget), (steps, steps - 1))
        self.assertFalse(self.model.calls)
        score_native_plans(self.model, [4], paths, max_steps=steps)
        self.assertEqual(len(self.model.calls), steps)

    def test_ties_use_token_id_order_and_stop_is_scored(self):
        self.model.flat = True
        tied = [[8, 50], [2, 50]]
        result = score_native_plans(self.model, [1], tied)
        self.assertEqual(result["winner"], 1)
        for score in result["scores"]:
            self.assertAlmostEqual(score, -2 * math.log(64))

    def test_bad_context_and_nonfinite_output(self):
        with self.assertRaises(ValueError):
            score_native_plans(self.model, [1] * 32768, [[2, 50]])
        self.assertFalse(self.model.calls)
        with patch.object(self.model, "logits_for", return_value=[math.nan] + [0.] * 63):
            with self.assertRaises(FloatingPointError):
                score_native_plans(self.model, [1], [[2, 50]])
