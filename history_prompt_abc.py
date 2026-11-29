"""Compare history data and serialization on common, frozen DEV prefixes."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from threading import Thread
from time import sleep

import diagnose
import history
import ledger
import run
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, load_bundle, shardOf
from eval_tools.io import digest
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from history_prompt_formats import ARMS, render
from source_provenance import runtime_sources
from transfer_run import PARENT_STEP, source


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
NAME = "history-prompt-abc-v1"
OUTPUT = RUNS / NAME
GPUS = 4
PANEL = "fixed_prefix"
N_CASES = 288
N_TOOLS = 97
CONTRASTS = (
    ("indexed", "control"),
    ("flat", "control"),
    ("indexed", "flat"),
    ("instruction", "control"),
    ("indexed", "instruction"),
)


def open_panel(paths):
    context = load_bundle(paths["registry"], paths["history_dev"], (PANEL,))
    names = {tool["name"] for tool in context.registry.tools}
    if len(names) != N_TOOLS or len(context.plan) != N_CASES or any(
        row["cohort"] != "supported" or row.get("dialogue_id") or not row.get("initial_prefix")
        for row in context.plan
    ):
        raise ValueError("Expected all 288 fixed-prefix supported cases and 97 domain functions")
    return context


def fixed_input(context, harness, row):
    neutral = sha256(f"{NAME}:{row['bootstrap_family_id']}".encode()).hexdigest()[:24]
    before = dict(harness.initial(context.registry, row), session_id=neutral)
    return before, harness.resolve(row, before)


def input_assets(*, check_only):
    base = history.read(ROOT / "experiments.json")["assets"]
    history_dev = history.read(history.CONFIG)["assets"]["history_dev"]
    names = ("registry", "tokenizer") if check_only else ("base", "registry", "tokenizer")
    references = {name: base[name] for name in names}
    references["history_dev"] = history_dev
    return {name: run.checked_asset(reference) for name, reference in references.items()}


def examine_inputs(context, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    core = api()
    harness = createActualHistoryHarness(core)
    names = {t["name"] for t in context.registry.tools}
    lengths = defaultdict(list)
    programs = 0
    for row in context.plan:
        before, resolved = fixed_input(context, harness, row)
        tools = core.modelTools(context.registry, before["semantic"], before["exchanges"])
        if not names <= {tool["name"] for tool in tools}:
            raise ValueError(f"Incomplete contract in {row['case_id']}")
        for batch in resolved["allowed_batches"]:
            after = core.applyModelOutput(context.registry, before, resolved["question"], core.encodeCalls(batch))
            if not harness.grade(context.registry, row, before, after, resolved)["success"]:
                raise ValueError(f"Authored program failed at {row['case_id']}")
            programs += 1
        for arm in ARMS:
            prompt = render(context.registry, core, before, resolved["question"], arm)
            tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
            if len(tokens) + 512 > 32768:
                raise ValueError(f"Prompt exceeds context in {row['case_id']} ({arm})")
            lengths[arm].append(len(tokens))
    difference = [c - b for c, b in zip(lengths["indexed"], lengths["flat"], strict=True)]
    print(f"Verified {len(context.plan)} fixed prefixes and {N_TOOLS} tools in all {len(ARMS)} conditions.")
    print(f"{programs} authored programs reproduce the automatic score.")
    print(f"Indexed minus flat input tokens: median {median(difference):g}, "
          f"range {min(difference):+d} to {max(difference):+d}.")


def evaluate_shard(context, path, arm, gpu, binding, generate):
    if path.is_symlink():
        raise ValueError("An observation shard must not be a symlink")
    selected = [row for row in context.plan if shardOf(row, GPUS) == gpu]
    saved = diagnose.recover_jsonl(path)
    if len(saved) > len(selected):
        raise ValueError("Saved observations exceed the frozen shard")
    core = api()
    harness = createActualHistoryHarness(core)
    with path.open("ab") as stream:
        for index, row in enumerate(selected):
            before, resolved = fixed_input(context, harness, row)
            question = resolved["question"]
            prompt = render(context.registry, core, before, question, arm)
            previous = saved[index] if index < len(saved) else None
            generation = previous["generation"] if previous is not None else {
                **generate(prompt), "diagnostic_worker_sha256": binding,
            }
            if generation.get("diagnostic_worker_sha256") != binding:
                raise ValueError("Saved result belongs to another condition, GPU or checkpoint")
            error = generation.get("error")
            if error not in (None, "context_overflow"):
                raise RuntimeError(f"Provider failed at {row['case_id']}: {error}")
            if error is None and generation.get("input_sha256") != digest(prompt):
                raise ValueError(f"Provider input differs from {row['case_id']}")
            record = full_observation(context, harness, row, before, resolved, prompt, generation)
            minimum = min(map(len, resolved["allowed_batches"]))
            receipt = compactObservation(dict(record, minimum_calls=minimum, policy_kind=row["policy"]["kind"]))
            if previous is not None:
                if history.canonical(previous) != history.canonical(receipt):
                    raise ValueError(f"Saved observation no longer reproduces: {row['case_id']}")
                continue
            diagnose.append_observation(stream, receipt)
            if index == len(saved) or (index + 1) % 25 == 0:
                print(f"[{arm} GPU {gpu}] DEV {index + 1}/{len(selected)}", flush=True)
    print(f"[{arm} GPU {gpu}] {len(selected)} observations verified", flush=True)


def worker(arm, gpu, lease, parent):
    run.verify_worker_lease(RUNS, lease)

    def watch_parent():
        os.read(parent, 1)
        os._exit(72)

    Thread(target=watch_parent, daemon=True).start()
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    manifest = diagnose.read(OUTPUT / "experiment.json")
    for record in manifest["code"]["files"]:
        diagnose.verify(record)
    diagnose.verify(manifest["disk_budget"])
    diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT)
    paths = {name: diagnose.verify(record) for name, record in manifest["assets"].items()}
    checkpoint = diagnose.verify(manifest["parent"]["checkpoint"])
    context = open_panel(paths)
    if (context.bundleHash != manifest["bundle_sha256"]
            or history.digest(context.plan) != manifest["plan_sha256"]):
        raise ValueError("DEV differs from the frozen experiment")
    binding = history.digest({"manifest": manifest, "arm": arm, "gpu": gpu})
    runtime = provider = None

    def generate(prompt):
        nonlocal runtime, provider
        if runtime is None:
            runtime, provider = diagnose.student_provider(checkpoint, manifest["assets"], gpu)
            if runtime.step != PARENT_STEP or runtime.tokenizer_sha256 != manifest["assets"]["tokenizer"]["sha256"]:
                raise ValueError("Loaded checkpoint step or tokenizer differs")
        return provider(prompt)

    try:
        evaluate_shard(context, OUTPUT / arm / f"gpu-{gpu}.jsonl", arm, gpu, binding, generate)
    finally:
        if runtime is not None:
            runtime.close()


def launch(arm, lease):
    read_fd, write_fd = os.pipe()
    processes = []
    try:
        for gpu in range(GPUS):
            command = [sys.executable, "-Bu", __file__, "--worker", arm, str(gpu), str(lease), str(read_fd)]
            processes.append(subprocess.Popen(command, cwd=ROOT, pass_fds=(lease, read_fd)))
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"{arm} worker failed: {codes}. Repeat the command after resolving the error.")
            if all(code == 0 for code in codes):
                return
            sleep(0.25)
    finally:
        os.close(write_fd)
        os.close(read_fd)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def is_pass(row):
    return row["success"] is True and row["critical_status"] == "none_observed"


def contrast(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Incomplete paired observation set")
    groups = defaultdict(lambda: [0, 0])
    slices = defaultdict(Counter)
    critical, resolved_critical = [], []
    lower = upper = 0
    for case_id, a in left.items():
        b = right[case_id]
        keys = ("before_sha256", "question", "bundle_sha256", "expected_model_call_batches",
                "bootstrap_family_id", "minimum_calls", "policy_kind")
        if any(a[key] != b[key] for key in keys):
            raise ValueError(f"Paired state, question or target differs at {case_id}")
        passed_a, passed_b = int(is_pass(a)), int(is_pass(b))
        uncertain_a, uncertain_b = (int(row["critical_status"] == "review_required") for row in (a, b))
        lower += passed_b - passed_a - uncertain_a
        upper += passed_b + uncertain_b - passed_a
        event = ("gain" if passed_b else "loss") if passed_a != passed_b else "unchanged"
        for key in ("all", a["policy_kind"], "multiple_required_calls" if a["minimum_calls"] > 1 else "single_call"):
            slices[key][event] += 1
        if a["critical_status"] != "detected" and b["critical_status"] == "detected":
            critical.append(case_id)
        if a["critical_status"] == "detected" and b["critical_status"] != "detected":
            resolved_critical.append(case_id)
        group = groups[a["bootstrap_family_id"]]
        group[0] += passed_b - passed_a
        group[1] += 1
    weights = list(groups.values())
    rng = Random(1729)
    estimates = []
    for _ in range(10000):
        sample = rng.choices(weights, k=len(weights))
        estimates.append(sum(g[0] for g in sample) / sum(g[1] for g in sample))
    estimates.sort()
    return {
        "cases": len(left), "by_policy_and_call_count": dict(slices),
        "net_gains": slices["all"]["gain"] - slices["all"]["loss"],
        "family_bootstrap_95_interval": [estimates[249], estimates[9749]],
        "bootstrap_families": len(groups), "net_bounds_with_unresolved": [lower, upper],
        "new_automatic_critical": critical, "no_longer_automatic_critical": resolved_critical,
    }


def collect(context, arm):
    paths = [OUTPUT / arm / f"gpu-{gpu}.jsonl" for gpu in range(GPUS)]
    rows = diagnose.merged_rows(paths, [row["case_id"] for row in context.plan])
    if history.infrastructure_failures(rows):
        raise RuntimeError("Infrastructure failures prevent a paired result")
    scores = createActualHistoryHarness(api()).summarize(context.plan, rows)
    tokens = [row["generation"]["input_tokens"] for row in rows if "input_tokens" in row["generation"]]
    return {row["case_id"]: row for row in rows}, {
        "scores": scores, "observations": [diagnose.record(path) for path in paths],
        "input_tokens": {"count": len(tokens), "median": median(tokens) if tokens else None},
    }


def print_report(result):
    for arm in ARMS:
        scores = result["arms"][arm]["scores"]
        supported = scores["supported"]
        print(f"{arm}: answer+state {supported['passed']}/{supported['planned']}, "
              f"critical {scores['critical_detected']}, unresolved {scores['critical_review_required']}")
    for name, paired in result["comparisons"].items():
        counts = paired["by_policy_and_call_count"]["all"]
        low, high = paired["net_bounds_with_unresolved"]
        print(f"{name}: {counts.get('gain', 0)} gained, {counts.get('loss', 0)} lost, "
              f"new critical {len(paired['new_automatic_critical'])}, unresolved bounds [{low:+d}, {high:+d}] cases")
    print(f"Report: {OUTPUT / 'result.json'}")


def execute(assets, context):
    diagnose.directory(Path("runs"))
    with ledger.execution_lease(RUNS) as lease:
        diagnose.directory(Path("runs") / NAME)
        complete = OUTPUT / "result.json"
        manifest_path = OUTPUT / "experiment.json"
        if complete.is_symlink() or manifest_path.is_symlink():
            raise ValueError("Comparison output cannot be redirected")
        if complete.exists():
            result = diagnose.read(complete)
            if result["manifest_sha256"] != history.digest(diagnose.read(manifest_path)):
                raise ValueError("Saved result has a different manifest")
            for arm in ARMS:
                for record in result["arms"][arm]["observations"]:
                    diagnose.verify(record)
            print_report(result)
            return
        origin, _ = source(assets)
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT, create=True)
        try:
            files = set(runtime_sources(ROOT)) | {
                "history_prompt_abc.py", "history_prompt_formats.py", "diagnose.py",
                "history.py", "run.py", "model.py", "ledger.py", "transfer_run.py",
                "diagnostics/student_evidence.py", "requirements.txt", "cluster",
            }
            manifest = diagnose.immutable(manifest_path, {
                "schema": 1, "parent": origin, "arms": list(ARMS),
                "assets": {k: assets[k][1] for k in ("base", "tokenizer", "registry", "history_dev")},
                "bundle_sha256": context.bundleHash, "plan_sha256": history.digest(context.plan),
                "runtime": run.four_gpu_identity(), "code": ledger.code_record(ROOT, sorted(files)),
                "disk_budget": diagnose.record(diagnose.ACTIVE_BUDGET.path),
                "decoding": {"strategy": "greedy", "context_tokens": 32768, "max_new_tokens": 512},
                "panel": PANEL, "cases_per_arm": len(context.plan), "domain_tools": N_TOOLS,
                "primary": "indexed minus control: complete answer and state on the same prefixes",
            })
            observations, arms = {}, {}
            for arm in ARMS:
                diagnose.directory(Path("runs") / NAME / arm)
                print(f"{arm}: step {PARENT_STEP}, {len(context.plan)} fixed prefixes on four V100s", flush=True)
                launch(arm, lease)
                observations[arm], arms[arm] = collect(context, arm)
            result = {
                "status": "complete", "release_ready": False, "optimizer_updates": 0,
                "independent_answer_review": False, "manifest_sha256": history.digest(manifest),
                "step": PARENT_STEP, "checkpoint": origin["checkpoint"], "arms": arms,
                "comparisons": {f"{a}_minus_{b}": contrast(observations[b], observations[a]) for a, b in CONTRASTS},
            }
            diagnose.publish_json(complete, result)
            print_report(result)
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--gpus", type=int, choices=(GPUS,))
    commands.add_argument("--check", action="store_true", help="Verify the frozen prompt comparison on CPU")
    commands.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            arm, gpu, lease, parent = args.worker
            if arm not in ARMS or not 0 <= int(gpu) < GPUS:
                raise ValueError("Invalid worker condition or GPU")
            worker(arm, int(gpu), int(lease), int(parent))
        else:
            assets = input_assets(check_only=args.check)
            paths = {name: entry[0] for name, entry in assets.items()}
            context = open_panel(paths)
            if args.check:
                examine_inputs(context, paths["tokenizer"])
            else:
                execute(assets, context)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
