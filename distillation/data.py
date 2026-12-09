"""Reproduce the two TRAIN history distributions and the frozen distillation DEV."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

from data_tools.transfer_contract import transferRegistry
from eval_tools.diagnose_data import materializeGeneration
from eval_tools.diagnose_dev import full_observation
from eval_tools.io import digest, require
from evaluation import api
from evaluation.functiongemma import decodeCalls
from evaluation.history_train import renderPrompt
from ledger import file_record
from training import scenario_dev, scenario_train
from . import author


ROOT = Path(__file__).resolve().parents[1]
DEV = Path(__file__).with_name("dev-v1.json")
DEV_SHA256 = "21b6ac4226bd1a9f03b476a435bc6cea35edf79019ea0337fd332e49795d816c"
REGISTRY = ROOT / "assets/registry.json"


@dataclass(frozen=True)
class Frame:
    before: dict
    row: dict
    resolved: dict
    prompt: str


def load_panel():
    raw, registry_bytes = DEV.read_bytes(), REGISTRY.read_bytes()
    require(digest(raw) == DEV_SHA256, "The distillation DEV artifact changed")
    source = json.loads(raw)
    require(source["schema"] == 1 and source["registry_file_sha256"] == digest(registry_bytes),
            "The distillation DEV registry changed")
    registry = transferRegistry(json.loads(registry_bytes))
    require(registry.fingerprint() == source["registry_fingerprint"] and len(registry.tools) == 97,
            "Incorrect distillation registry")
    for receipt in source["provenance"]["excluded_source_artifacts"]:
        require(file_record(ROOT / receipt["path"], relative_to=ROOT) == receipt,
                f"Changed source used for TRAIN/DEV separation: {receipt['path']}")
    plan, pairs, census = [], set(), Counter()
    for number, item in enumerate(source["scenarios"], 1):
        a, b = (source["atoms"][index] for index in item["atoms"])
        key = scenario_dev.pair_key(a["call"], b["call"])
        require(key not in pairs and int(key[:2], 16) % 4 == 0, "Invalid DEV scientific pair")
        pairs.add(key)
        design, variant = item["design"], item["variant"]
        turns, primary = author.dialogue(a, b, design, variant)
        census[design] += 1
        root = f"distill-dev-1-{number:04}"
        for index, (question, policy) in enumerate(turns, 1):
            plan.append({"case_id": f"{root}-t{index}", "family_id": root, "bootstrap_family_id": design,
                         "dialogue_id": root, "turn_index": index, "primary": index == primary,
                         "design_family": design, "pair_key": key, "question": question, "policy": policy,
                         "reference_eligible": policy["kind"] not in ("fresh", "ambiguous"),
                         "split": "dev", "panel": "closed_loop", "cohort": "supported"})
    require(len(pairs) == 1024 and census == dict.fromkeys(author.DESIGNS, 64), "Invalid distillation DEV census")
    for question in source["outside"]:
        root = "distill-dev-1-out-" + digest(question)[:20]
        plan.append({"case_id": root, "family_id": root, "bootstrap_family_id": root,
                     "dialogue_id": None, "turn_index": 1, "primary": False, "design_family": "outside_scope",
                     "question": question, "policy": {"kind": "fresh", "calls": [{"name": "decline_request", "arguments": {}}]},
                     "reference_eligible": False, "split": "dev", "panel": "challenge", "cohort": "outside_scope"})
    require(len(plan) == 3712 and len({row["case_id"] for row in plan}) == 3712, "Invalid DEV planned denominator")
    return SimpleNamespace(registry=registry, plan=plan, bundleHash=digest({
        "dev": digest(raw), "registry": registry.fingerprint(), "plan": digest(plan)}), metadata=source)


def load_inputs():
    panel = load_panel()
    roots = scenario_train.load_roots()
    require(not {root["science_pair_sha256"] for root in roots}
            & {row["pair_key"] for row in panel.plan if "pair_key" in row}, "A TRAIN pair occurs in DEV")
    replay_ids = scenario_train.replay_ids(panel.registry)
    return SimpleNamespace(registry=panel.registry, roots=roots, panel=panel, replay_ids=replay_ids,
                           receipts={"dev": file_record(DEV, relative_to=ROOT),
                                     "train": file_record(scenario_train.corpus.DATA, relative_to=ROOT),
                                     "registry": file_record(REGISTRY, relative_to=ROOT),
                                     "replay": file_record(scenario_train.corpus.WEEK, relative_to=ROOT)})


def trajectory(root, registry):
    """Yield the actual before-state and consume one complete generated native batch per turn."""
    core = api()
    harness = scenario_dev.make_harness(core)
    state = core.createSession(registry, {"dialogueVersion": 2, "sessionId": "local-session"})
    previous = None
    for index, turn in enumerate(root["turns"], 1):
        if (len(state["exchanges"]) == 2 and state["exchanges"][-1]["outcome"] == "error"
                and turn["policy"]["kind"] == "retry" and previous["policy"]["kind"] == "fresh"):
            turn = {**turn, "question": "Could you retry my second request with its original details?",
                    "policy": {"kind": "retry", "target_exchange": 2, "calls": previous["policy"]["calls"]}}
        requested, resolved = scenario_train.label(harness, turn, state)
        previous = requested
        row = {**requested, "family_id": root["family_id"], "bootstrap_family_id": root["workflow"],
               "dialogue_id": root["root_id"], "turn_index": index, "primary": index == len(root["turns"]),
               "design_family": root["workflow"], "split": "train", "panel": "closed_loop", "cohort": "supported",
               "reference_eligible": requested["policy"]["kind"] not in ("fresh", "ambiguous")}
        prompt = renderPrompt(registry, core, state, resolved["question"])
        generation = yield Frame(state, row, resolved, prompt)
        require(isinstance(generation, dict), "A trajectory needs the actual generated record")
        state = materializeGeneration(registry, state, resolved["question"], native_generation(generation))


def native_generation(record):
    """Use a provider's authenticated native conversion while preserving its raw transport receipt."""
    raw = record.get("native_text", record.get("raw_text"))
    require(isinstance(raw, str) and type(record.get("complete")) is bool, "Invalid native generation")
    normalized = {"raw_text": raw, "complete": record["complete"],
                  "raw_ids": record.get("raw_ids", record.get("raw_token_ids")),
                  "finish_reason": record.get("finish_reason"), "provider_kind": record.get("provider_kind", record.get("provider"))}
    if record.get("error"):
        normalized["error"] = record["error"]
    return normalized


def grade(frame, generation, registry):
    """Admit a teacher label only after its full answer and semantic state match an allowed outcome."""
    require(generation.get("input_sha256", digest(frame.prompt)) == digest(frame.prompt),
            "Teacher target belongs to another question or displayed history")
    harness = scenario_dev.make_harness(api())
    context = SimpleNamespace(registry=registry, bundleHash=digest(["distillation-train", registry.fingerprint()]))
    observation = full_observation(context, harness, frame.row, frame.before, frame.resolved, frame.prompt,
                                   native_generation(generation))
    admitted = observation["success"] is True and observation["critical_status"] == "none_observed"
    return {**observation, "admitted": admitted}


def target(frame, generation, registry):
    observation = grade(frame, generation, registry)
    require(observation["admitted"], f"Teacher target failed answer+state verification: {frame.row['case_id']}")
    normalized = native_generation(generation)
    calls = decodeCalls(normalized["raw_text"])
    require(calls, "An admitted training target needs complete native calls")
    return {"case_id": frame.row["case_id"], "family_id": frame.row["family_id"],
            "question": frame.resolved["question"], "calls": calls, "target": api().encodeCalls(calls),
            "model_input": frame.prompt, "before_sha256": digest(frame.before),
            "answer_state_verified": True}


def replay_examples(inputs):
    """Yield the fixed, all-function replay rows and their exact shared contract prefix."""
    yield from scenario_train.replay_rows(inputs.replay_ids)


def check_panel(panel=None):
    """Replay all planned allowed programs, counting every authored turn without model inference."""
    panel = load_panel() if panel is None else panel
    core, harness = api(), scenario_dev.make_harness(api())
    states, coverage, count = {}, Counter(), 0
    for row in panel.plan:
        key = row["dialogue_id"]
        before = states.get(key) if key else None
        before = harness.initial(panel.registry, row) if before is None else before
        resolved = harness.resolve(row, before)
        for calls in resolved["allowed_batches"]:
            raw = core.encodeCalls(calls)
            after = core.applyModelOutput(panel.registry, before, resolved["question"], raw)
            verdict = harness.grade(panel.registry, row, before, after, resolved)
            require(verdict["success"] and verdict["critical_status"] == "none_observed",
                    f"Unexecutable or inconsistent DEV target: {row['case_id']}")
        calls = resolved["allowed_batches"][0]
        coverage.update(call["name"] for call in calls if call["name"] in {tool["name"] for tool in panel.registry.tools})
        if key:
            states[key] = core.applyModelOutput(panel.registry, before, resolved["question"], core.encodeCalls(calls))
        count += 1
    require(count == len(panel.plan) == 3712, "Missing DEV target")
    require(set(coverage) == {tool["name"] for tool in panel.registry.tools}, "A declared function lacks a DEV target")
    return {"cases": count, "dialogues": len(states), "primary": sum(row["primary"] for row in panel.plan),
            "outside_scope": sum(row["cohort"] == "outside_scope" for row in panel.plan),
            "functions": len(coverage), "bundle_sha256": panel.bundleHash,
            "independent_scientific_review": False}


if __name__ == "__main__":
    print(json.dumps(check_panel(), sort_keys=True))
