"""Outcome-blind stratified sample of complete dialogues from the public scenario DEV."""

from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from types import SimpleNamespace

from eval_tools.diagnose_dev import full_observation
from eval_tools.io import digest, require
from evaluation import api
from evaluation.history_train import renderPrompt
from evaluation.model_tools import modelTools
from evaluation.session import sessionHistory
from training import scenario_dev


SAMPLING_SEED = "native-plan-choice-expanded-v1"
PER_VARIANT = 4


@lru_cache(maxsize=1)
def _sample():
    original = scenario_dev.load_panel()
    asset = scenario_dev.ASSET.read_bytes()
    require(digest(asset) == scenario_dev.ASSET_SHA256, "Scenario DEV changed during selection")
    scenarios = json.loads(asset)["scenarios"]
    groups, strata = defaultdict(list), defaultdict(list)
    for row in original.plan:
        if row["dialogue_id"] is not None:
            groups[row["dialogue_id"]].append(row)
    for (identifier, turns), source in zip(groups.items(), scenarios, strict=True):
        require(turns[0]["design_family"] == source["design"], "Scenario design and plan disagree")
        strata[source["design"], source["variant"]].append(identifier)

    sampled = {}
    for family in scenario_dev.SEMANTIC_FAMILIES:
        for variant in range(4):
            population = strata[family, variant]
            require(len(population) == 16, "Unexpected scenario DEV stratum size")
            ordered = sorted(population, key=lambda identifier: (digest([SAMPLING_SEED, identifier]), identifier))
            sampled[family, variant] = ordered[:PER_VARIANT]
    # Each round contains every design. Rotate positions across GPU shards and
    # vary the wording offset between blocks so each GPU also sees every variant.
    episodes = {}
    families = scenario_dev.SEMANTIC_FAMILIES
    for block in range(PER_VARIANT):
        for wording in range(4):
            round_index = 4 * block + wording
            for slot in range(len(families)):
                design_index = (slot + round_index) % len(families)
                family = families[design_index]
                variant = (wording + design_index + block) % 4
                identifier = sampled[family, variant][block]
                episodes[identifier] = groups[identifier]
    fingerprint = digest({"source": original.bundleHash, "seed": SAMPLING_SEED,
                          "per_wording_variant": PER_VARIANT, "ordered_dialogues": list(episodes)})
    return original.registry, episodes, fingerprint


def dialogue_ids():
    return tuple(_sample()[1])


def dialogue_families():
    return {key: rows[0]["design_family"] for key, rows in _sample()[1].items()}


def panel_sha256():
    return _sample()[2]


def _generation(value, decode):
    """Translate a selected plan or native greedy receipt to the scenario runner's contract."""
    if isinstance(value, str):
        return {"raw_text": value, "complete": True}
    if isinstance(value, (tuple, list)):
        require(decode is not None, "A native token sequence needs a decoder")
        ids = list(value)
        value = {"raw_text": decode(ids), "raw_ids": ids, "complete": bool(ids and ids[-1] == 50)}
    require(isinstance(value, dict), "Unrecognised native prediction")
    if value.get("error"):
        require(value["error"] in ("inference_failed", "context_overflow"), "Unknown provider error")
        return value
    ids = value.get("raw_ids")
    require(isinstance(value.get("raw_text"), str) and type(value.get("complete")) is bool
            and isinstance(ids, list) and 1 <= len(ids) <= 512
            and all(type(i) is int and 0 <= i < 262144 for i in ids) and 50 not in ids[:-1]
            and value["complete"] == (ids[-1] == 50), "Invalid native generation receipt")
    return {"provider_kind": "functiongemma", "finish_reason": "complete_batch" if value["complete"] else "length",
            **value}


def evaluate(predict, *, decode=None, dialogue_ids=None):
    """Grade each arm with the historical evaluator, using only that arm's preceding replies."""
    registry, episodes, fingerprint = _sample()
    selected = list(episodes if dialogue_ids is None else dialogue_ids)
    require(bool(selected) and len(selected) == len(set(selected)) and set(selected) <= episodes.keys(),
            "Expected distinct sampled dialogue IDs")
    plan = [row for key in selected for row in episodes[key]]
    context = SimpleNamespace(registry=registry, plan=plan, bundleHash=fingerprint)
    rows = []
    core = api()
    harness = scenario_dev.make_harness(core)
    for row in plan:
        if row["turn_index"] == 1:
            state = harness.initial(registry, row)
        resolved = harness.resolve(row, state)
        question = resolved["question"]
        prompt = renderPrompt(registry, core, state, question)
        view = dict(question=question, prompt=prompt, history=sessionHistory(state),
                    tools=deepcopy(modelTools(registry, state["semantic"], state["exchanges"])),
                    state=deepcopy(state))
        generation = _generation(predict(view), decode)
        graded = full_observation(context, harness, row, state, resolved, prompt, generation)
        state = graded.pop("after")
        del graded["before"]
        exchange = state["exchanges"][-1]
        graded["allowed_batches"] = graded.pop("expected_model_call_batches")
        graded.update(selected_calls=exchange.get("model_calls"), raw_output=exchange.get("raw_output"),
                      generation=exchange.get("generation"), assistant=exchange["assistant"],
                      outcome=exchange["outcome"], error_code=exchange.get("error_code"))
        rows.append(graded)
    return dict(panel_sha256=fingerprint, rows=rows, summary=scenario_dev.summarize_panel(context, rows))


@lru_cache(maxsize=1)
def check_panel():
    """Validate all allowed programs along a complete oracle trajectory for every sampled dialogue."""
    registry, episodes, fingerprint = _sample()
    core = api()
    harness = scenario_dev.make_harness(core)
    functions, executed = set(), 0
    for turns in episodes.values():
        state = harness.initial(registry, turns[0])
        for row in turns:
            resolved = harness.resolve(row, state)
            first = None
            for batch in resolved["allowed_batches"]:
                raw = core.encodeCalls(batch)
                require(core.decodeCalls(raw) == batch, f"Native round-trip failed at {row['case_id']}")
                after = core.applyModelOutput(registry, state, resolved["question"], raw)
                grade = harness.grade(registry, row, state, after, resolved)
                require(grade["success"] and grade["critical_status"] == "none_observed",
                        f"Invalid scenario oracle at {row['case_id']}")
                functions.update(c["name"] for c in batch if registry.tool(c["name"]))
                executed += 1
                if first is None:
                    first = after
            state = first
    return dict(panel_sha256=fingerprint, source_sha256=scenario_dev.ASSET_SHA256,
                dialogues=len(episodes), turns=sum(map(len, episodes.values())), executed_alternatives=executed,
                sampled_by_family=dict(Counter(dialogue_families().values())), domain_functions=len(functions),
                verification="oracle_replay_only")
