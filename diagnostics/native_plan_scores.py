"""Score canonical FunctionGemma batches on the same token path as native greedy."""

from dataclasses import dataclass
from itertools import groupby
import math

from diagnostics.new_fit_workers import LIMIT, STOP, validate_ids


class PlanScoreBudgetError(ValueError):
    def __init__(self, required_steps, budget):
        self.required_steps = required_steps
        self.budget = budget
        super().__init__(f"Scoring requires {required_steps} model steps; budget is {budget}")


def _validate_plan(ids, max_new_tokens):
    validate_ids(list(ids))
    if not 2 <= len(ids) <= max_new_tokens or ids[-1] != STOP:
        raise ValueError("Expected complete native plan IDs ending in exactly one STOP")


def encode_native_plan(tokenizer, prompt, completion, *, prompt_ids=None):
    """Split the untruncated joint encoding at the verified greedy prompt boundary."""
    if prompt_ids is None:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    full_ids = tokenizer.encode(prompt + completion, add_special_tokens=False).ids
    candidate = tokenizer.encode(completion, add_special_tokens=False).ids
    if not prompt_ids or full_ids != [*prompt_ids, *candidate]:
        raise ValueError("Tokenization changed the native plan or the greedy prompt boundary")
    _validate_plan(candidate, LIMIT)
    return prompt_ids, candidate


@dataclass(frozen=True)
class _Group:
    tokens: tuple
    children: tuple = ()
    candidate: int | None = None

    def decode_steps(self):
        # STOP consumes its parent's log probability and never needs another forward.
        return len(self.tokens) - (self.candidate is not None) + sum(c.decode_steps() for c in self.children)


def _group(sorted_paths, start, forks):
    if len(sorted_paths) == 1:
        path, index = sorted_paths[0]
        return _Group(path[start:], candidate=index)
    first, last = sorted_paths[0][0], sorted_paths[-1][0]
    split = start
    while first[split] == last[split]:
        split += 1
    if forks:
        groups = groupby(sorted_paths, key=lambda row: row[0][split])
        children = tuple(_group(list(rows), split, forks - 1) for _, rows in groups)
    else:
        children = tuple(_Group(path[split:], candidate=index) for path, index in sorted_paths)
    return _Group(first[start:split], children)


def _tree(candidate_ids, max_new_tokens):
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= LIMIT:
        raise ValueError("Invalid native generation limit")
    paths = []
    for candidate in candidate_ids:
        path = tuple(candidate)
        _validate_plan(path, max_new_tokens)
        paths.append(path)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected nonempty, distinct native token paths")
    # Keep snapshots only at the first two branching levels, regardless of path length.
    # Below them, recompute shared suffix prefixes and count every forward in the budget.
    tree = _group(sorted((path, i) for i, path in enumerate(paths)), 0, forks=1)
    return paths, tree


def native_score_steps(candidate_ids, *, max_new_tokens=LIMIT):
    """Exact cost in model forwards: one prefill plus all scheduled single-token decodes."""
    _, tree = _tree(candidate_ids, max_new_tokens)
    return 1 + tree.decode_steps()


def score_native_plans(runtime, prompt_ids, candidate_ids, *, max_steps=384, max_new_tokens=LIMIT):
    """Sum unmasked, full-vocabulary conditional log probabilities through STOP."""
    import torch
    from model import CONTEXT, LAYERS, Runtime

    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("Expected a positive model step budget")
    paths, tree = _tree(candidate_ids, max_new_tokens)
    Runtime._validate_tokens(prompt_ids, CONTEXT - max_new_tokens)
    steps = 1 + tree.decode_steps()
    if steps > max_steps:
        raise PlanScoreBudgetError(steps, max_steps)

    def advance(tokens, offset, past):
        # Mirror Runtime.generate, including offsets and local/global KV behavior.
        hidden = runtime._embed(tokens)
        cache = []
        for layer in range(LAYERS):
            previous = None if past is None else past[layer]
            hidden, kv = runtime._layer(hidden, layer, offset, previous, cache=True)
            cache.append(kv)
        logits = runtime._logits(hidden[:, -1:])[0, 0].float()
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Nonfinite native scoring logits")
        return cache, torch.log_softmax(logits, dim=-1, dtype=torch.float64)

    scores = [None] * len(paths)

    def visit(group, cache, log_probs, offset, score):
        for token in group.tokens:
            score += log_probs[token].item()
            if token != STOP:
                cache, log_probs = advance([token], offset, cache)
                offset += 1
        if group.candidate is not None:
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite native plan score")
            scores[group.candidate] = score
            return
        for child in group.children:
            visit(child, cache, log_probs, offset, score)

    with torch.no_grad():
        cache, log_probs = advance(prompt_ids, 0, None)
        visit(tree, cache, log_probs, len(prompt_ids), 0.0)
    winner = min(range(len(paths)), key=lambda index: (-scores[index], paths[index]))
    return {"scores": scores, "winner": winner, "steps": steps, "prefills": 1}
