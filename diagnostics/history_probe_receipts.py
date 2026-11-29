"""Replay and verify the completed two-arm history probe from its saved generations."""

from pathlib import Path

import history_probe_data as data
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from history_probe import ARMS, NAME, conservative_paired_interval, paired_probability
from history_prompt_abc import GPUS, N_TOOLS, PARENT_STEP, contrast, is_pass
from source_provenance import runtime_sources

from .inspect_history_prompt_abc import verify_shard
from .student_evidence import ROOT, digest, inventory, read, verify


N_CASES = 192


def replay_sources(root):
    return set(runtime_sources(root)) | {
        "history_probe.py", "history_probe_data.py", "history_prompt_abc.py", "history_prompt_formats.py",
        "history.py", "diagnostics/student_evidence.py",
    }


def verified_panel(root, manifest, result):
    if (manifest["name"] != NAME or manifest["schema"] != 1 or manifest["arms"] != list(ARMS)
            or manifest["parent"]["name"] != "treatment-1729" or manifest["parent"]["step"] != PARENT_STEP
            or manifest["cases_per_arm"] != N_CASES or manifest["domain_tools"] != N_TOOLS
            or manifest["decoding"] != {"strategy": "greedy", "context_tokens": 32768, "max_new_tokens": 512}
            or result["manifest_sha256"] != digest(manifest) or result["checkpoint"] != manifest["parent"]["checkpoint"]
            or result["status"] != "complete" or result["step"] != PARENT_STEP or result["optimizer_updates"] != 0
            or result["release_ready"] is not False or result["independent_answer_review"] is not False
            or set(result["arms"]) != set(ARMS)):
        raise ValueError("Expected the completed two-arm history probe from treatment step 7991")
    sources = inventory(manifest["code"]["files"])
    for name in sorted(replay_sources(root)):
        if name not in sources:
            raise ValueError(f"Missing evaluator source receipt: {name}")
        verify(root, root / name, sources[name])
    files = {"registry": "assets/registry.json", "probe": data.FILES["probe"][0]}
    paths = {key: verify(root, root / name, manifest["assets"][key]) for key, name in files.items()}
    panel = data.load_panel(paths)
    if (len(panel.plan) != N_CASES or panel.bundleHash != manifest["bundle_sha256"]
            or digest(panel.plan) != manifest["plan_sha256"]):
        raise ValueError("Frozen probe inputs or case order differ")
    return panel


def verified_pair(plan, control, indexed, saved):
    expected = contrast(control, indexed)
    blocks = {}
    for row in plan:
        case_id = row["case_id"]
        block = blocks.setdefault(row["design_block"], {"cases": 0, "gains": 0, "losses": 0})
        delta = int(is_pass(indexed[case_id])) - int(is_pass(control[case_id]))
        block["cases"] += 1
        block["gains"] += int(delta == 1)
        block["losses"] += int(delta == -1)
    counts = expected["by_policy_and_call_count"]["all"]
    gains, losses = counts.get("gain", 0), counts.get("loss", 0)
    expected.update(by_design_block=blocks, exact_two_sided_mcnemar_p=paired_probability(gains, losses),
                    conservative_paired_95_interval=conservative_paired_interval(gains, losses, len(plan)))
    if expected != saved:
        raise ValueError("Saved paired probe results differ from the replay")


def load_run(root=ROOT):
    root = Path(root).resolve(strict=True)
    output = root / "runs" / NAME
    manifest = read(root, output / "experiment.json")
    result = read(root, output / "result.json")
    context = verified_panel(root, manifest, result)
    core = api()
    harness = createActualHistoryHarness(core)
    aligned, expanded = {}, {}
    for arm in ARMS:
        arm_result = result["arms"][arm]
        files = inventory(arm_result["observations"])
        paths = [output / arm / f"gpu-{gpu}.jsonl" for gpu in range(GPUS)]
        if set(files) != {path.relative_to(root).as_posix() for path in paths}:
            raise ValueError(f"Incomplete or unexpected shard inventory in {arm}")
        receipts, observations = {}, {}
        for gpu, path in enumerate(paths):
            verify(root, path, files[path.relative_to(root).as_posix()])
            compact, full = verify_shard(context, path, manifest, arm, gpu, core, harness)
            if any(r["generation"].get("error") for r in compact.values()):
                raise ValueError(f"Generation failed in saved {arm} probe")
            receipts.update(compact)
            observations.update(full)
        ordered = {row["case_id"]: receipts[row["case_id"]] for row in context.plan}
        if harness.summarize(context.plan, ordered.values()) != arm_result["scores"]:
            raise ValueError(f"Saved scores differ from the replay for {arm}")
        aligned[arm], expanded[arm] = ordered, observations
    verified_pair(context.plan, aligned["control"], aligned["indexed"], result["indexed_minus_control"])
    return context, aligned, expanded
