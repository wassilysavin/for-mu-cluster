"""Explain regressions in the saved fixed-prefix history comparison."""

from collections import Counter
import json
from pathlib import Path
import sys

from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, shardOf
from eval_tools.io import digest as prompt_digest
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from evaluation.functiongemma import decodeCalls
from evaluation.schema import ContractError, canonical
from history_prompt_abc import (
    ARMS, GPUS, NAME, N_CASES, N_TOOLS, PANEL, PARENT_STEP, contrast, fixed_input, is_pass, open_panel,
)
from history_prompt_formats import render
from source_provenance import runtime_sources

from .inspect_qwen_failures import argument_differences, compare_calls, json_key
from .student_evidence import ROOT, digest, inventory, read, verify


ASSETS = {"registry": "assets/registry.json", "history_dev": "assets/actual-history-v3-dev.json"}


def select_cases(control, indexed):
    if control.keys() != indexed.keys():
        raise ValueError("Control and indexed case IDs differ")
    selected = []
    for case_id, baseline in control.items():
        candidate = indexed[case_id]
        loss = is_pass(baseline) and not is_pass(candidate)
        new_critical = baseline["critical_status"] != "detected" and candidate["critical_status"] == "detected"
        if loss or new_critical:
            selected.append((case_id, loss, new_critical))
    return selected


def verify_shard(context, path, manifest, arm, gpu, core, harness):
    selected = [row for row in context.plan if shardOf(row, GPUS) == gpu]
    binding = digest({"manifest": manifest, "arm": arm, "gpu": gpu})
    compact, expanded = {}, {}
    with path.open("rb") as stream:
        for row in selected:
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError(f"Incomplete saved shard: {path}")
            saved = json.loads(line)
            if saved["case_id"] != row["case_id"]:
                raise ValueError(f"Unexpected case order in {path}")
            generation = saved["generation"]
            if generation["diagnostic_worker_sha256"] != binding:
                raise ValueError(f"Wrong worker binding in {path}")
            before, resolved = fixed_input(context, harness, row)
            prompt = render(context.registry, core, before, resolved["question"], arm)
            error = generation.get("error")
            if error not in (None, "context_overflow"):
                raise ValueError(f"Infrastructure failure in {path}: {error}")
            if error is None and generation.get("input_sha256") != prompt_digest(prompt):
                raise ValueError(f"Input hash differs for {row['case_id']} ({arm})")
            observation = full_observation(context, harness, row, before, resolved, prompt, generation)
            replayed = compactObservation(dict(
                observation, minimum_calls=min(map(len, resolved["allowed_batches"])),
                policy_kind=row["policy"]["kind"],
            ))
            if canonical(replayed) != canonical(saved):
                raise ValueError(f"Saved receipt does not reproduce: {row['case_id']} ({arm})")
            compact[row["case_id"]] = saved
            expanded[row["case_id"]] = observation
        if stream.read(1):
            raise ValueError(f"Extra observations in {path}")
    return compact, expanded


def verify_manifest(root, manifest, result):
    if (result["status"] != "complete" or result["step"] != PARENT_STEP or result["optimizer_updates"] != 0
            or result["manifest_sha256"] != digest(manifest)
            or manifest["parent"]["step"] != PARENT_STEP
            or result["checkpoint"] != manifest["parent"]["checkpoint"]
            or manifest["panel"] != PANEL or manifest["schema"] != 1
            or manifest["arms"] != list(ARMS) or manifest["cases_per_arm"] != N_CASES
            or manifest["domain_tools"] != N_TOOLS or set(result["arms"]) != set(ARMS)):
        raise ValueError("Expected the completed 7991 fixed-prefix experiment")
    code = inventory(manifest["code"]["files"])
    required = set(runtime_sources(root)) | {"history_prompt_abc.py", "history_prompt_formats.py"}
    if not required <= code.keys() or any(Path(name).is_absolute() or ".." in Path(name).parts for name in code):
        raise ValueError("Missing or invalid experiment code receipts")
    for name in sorted(required):
        verify(root, root / name, code[name])
    paths = {name: verify(root, root / relative, manifest["assets"][name]) for name, relative in ASSETS.items()}
    context = open_panel(paths)
    if context.bundleHash != manifest["bundle_sha256"] or digest(context.plan) != manifest["plan_sha256"]:
        raise ValueError("DEV bundle or fixed case order has changed")
    return context


def load_run(root):
    output = root / "runs" / NAME
    manifest = read(root, output / "experiment.json")
    result = read(root, output / "result.json")
    context = verify_manifest(root, manifest, result)
    core = api()
    harness = createActualHistoryHarness(core)
    aligned, expanded = {}, {}
    for arm in ARMS:
        entries = inventory(result["arms"][arm]["observations"])
        paths = [output / arm / f"gpu-{gpu}.jsonl" for gpu in range(GPUS)]
        if set(entries) != {path.relative_to(root).as_posix() for path in paths}:
            raise ValueError(f"Missing or unexpected shard receipt in {arm}")
        compact_rows, full_rows = {}, {}
        for gpu, path in enumerate(paths):
            verify(root, path, entries[path.relative_to(root).as_posix()])
            compact, full = verify_shard(context, path, manifest, arm, gpu, core, harness)
            compact_rows.update(compact)
            full_rows.update(full)
        ordered = {row["case_id"]: compact_rows[row["case_id"]] for row in context.plan}
        if harness.summarize(context.plan, ordered.values()) != result["arms"][arm]["scores"]:
            raise ValueError(f"Saved scores differ from replay for {arm}")
        aligned[arm], expanded[arm] = ordered, full_rows
    primary = contrast(aligned["control"], aligned["indexed"])
    if canonical(primary) != canonical(result["comparisons"]["indexed_minus_control"]):
        raise ValueError("Saved primary comparison differs from the replay")
    return context, aligned, expanded


def saved_calls(observation):
    generation = observation["generation"]
    if generation.get("error") or not generation["complete"]:
        return None
    try:
        return decodeCalls(generation["raw_text"])
    except ContractError:
        return None


def first_difference(control, indexed):
    if control is None or indexed is None:
        return "native batch unavailable"
    if json_key(control) == json_key(indexed):
        return "same calls"
    if Counter(map(json_key, control)) == Counter(map(json_key, indexed)):
        return "call order"
    for slot, (left, right) in enumerate(zip(control, indexed), 1):
        if left["name"] != right["name"]:
            return f"call {slot} function {left['name']} → {right['name']}"
        changes = argument_differences(left["arguments"], right["arguments"])
        if changes:
            return f"call {slot} {changes[0]['kind']} {changes[0]['path']}"
    return f"call count {len(control)} → {len(indexed)}"


def compact_json(value, limit):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def verdict(row):
    if is_pass(row):
        return "pass"
    if row["critical_status"] == "detected":
        return "critical/" + (row["critical_category"] or "other")
    if row["critical_status"] == "review_required":
        return "unresolved/" + (row["failure_category"] or "other")
    return row["failure_category"] or "nonpass"


def describe_case(context, core, case_id, loss, new_critical, aligned, expanded):
    control, indexed = (expanded[arm][case_id] for arm in ("control", "indexed"))
    a_calls, c_calls = map(saved_calls, (control, indexed))
    tag = ", ".join(label for flag, label in ((loss, "loss"), (new_critical, "new critical")) if flag)
    row = aligned["indexed"][case_id]
    lines = [
        f"[{tag}] {case_id} ({row['policy_kind']})",
        "  Q " + compact_json(indexed["question"], 230),
        "  " + " | ".join(f"{arm}={verdict(aligned[arm][case_id])}" for arm in ARMS),
        f"  First call difference: {first_difference(a_calls, c_calls)}",
    ]
    for arm, observation, calls in (("control", control, a_calls), ("indexed", indexed, c_calls)):
        last = observation["after"]["exchanges"][-1]
        error = f"/{last['error_code']}" if last.get("error_code") else ""
        stop = observation["generation"].get("finish_reason") or observation["generation"].get("error") or "unknown"
        payload = compact_json(calls, 320) if calls is not None else compact_json(
            observation["generation"].get("raw_text", ""), 130,
        )
        lines.append(f"  {arm} [{last['outcome']}{error}, stop={stop}] {payload}")
    allowed = indexed["expected_model_call_batches"]
    if c_calls is not None:
        nearest = compare_calls(c_calls, allowed)
        match = nearest["cost"] == 0
        ambiguity = " (tied alignment)" if nearest["alignment_ambiguous"] else ""
        label = "Exact allowed calls" if match else "Closest frozen calls" + ambiguity
        lines.append(f"  {label} {compact_json(nearest['expected'], 330)}")
    expected, selected = indexed["expected_reference_alternatives"], indexed["selected_reference_targets"]
    if any(expected) or selected:
        lines.append(f"  References: allowed={compact_json(expected, 100)}, indexed={compact_json(selected, 100)}")
    shown_a, shown_c = (obs["after"]["exchanges"][-1]["assistant"] for obs in (control, indexed))
    state_match = canonical(control["after"]["semantic"]) == canonical(indexed["after"]["semantic"])
    if shown_a == shown_c:
        lines.append(f"  Same displayed reply; state {'matches' if state_match else 'differs'}.")
    else:
        lines.append(f"  Replies: control={compact_json(shown_a, 120)} | indexed={compact_json(shown_c, 120)}")
    expected_states = [core.applyModelOutput(context.registry, indexed["before"], indexed["question"],
                                            core.encodeCalls(batch)) for batch in allowed]
    indexed_state = canonical(indexed["after"]["semantic"])
    display_matches = sum(state["exchanges"][-1]["assistant"] == shown_c for state in expected_states)
    state_matches = sum(canonical(state["semantic"]) == indexed_state for state in expected_states)
    lines.append(f"  Indexed matches across {len(allowed)} allowed alternatives: "
                 f"reply {display_matches}, state {state_matches}.")
    return lines


def inspect(root=ROOT):
    context, aligned, expanded = load_run(Path(root).resolve(strict=True))
    core = api()
    selected = select_cases(aligned["control"], aligned["indexed"])
    lost = sum(loss for _, loss, _ in selected)
    critical = sum(new for _, _, new in selected)
    overlap = lost + critical - len(selected)
    groups = Counter(aligned["indexed"][case_id]["policy_kind"] for case_id, _, _ in selected)
    outcomes = Counter(verdict(aligned["indexed"][case_id]) for case_id, _, _ in selected)
    lines = [
        f"Indexed vs control: {lost} losses, {critical} new automatic critical flags, "
        f"{overlap} overlap ({len(selected)} distinct cases).",
        "Policies " + compact_json(dict(groups), 400),
        "Indexed verdicts " + compact_json(dict(outcomes), 400),
    ]
    for item in selected:
        lines.extend(["", *describe_case(context, core, *item, aligned, expanded)])
    lines.extend(["", "Frozen scores reproduced from saved outputs. New critical flags and unresolved "
                  "verdicts are automatic. No model loaded or saved observations changed."])
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        print(inspect())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        sys.exit(f"History prompt comparison: {error}")
