"""Compare the stock prompt and nested history index on freshly authored dialogue roots."""

import argparse
from contextlib import ExitStack
from math import comb
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import sleep

import diagnose
import history
import ledger
import run
from eval_tools.diagnose_dev import shardOf
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
import history_probe_data as data
from history_prompt_abc import GPUS, ROOT, RUNS, contrast, evaluate_shard, input_assets, is_pass
from source_provenance import runtime_sources
from transfer_run import PARENT_STEP, source


NAME = "history-probe-v1"
ARMS = ("control", "indexed")
OUTPUT = RUNS / NAME


def assets_for_probe(check_only):
    assets = input_assets(check_only=check_only)
    for name, (path, fingerprint) in data.FILES.items():
        assets[name] = run.checked_asset({"path": path, "sha256": fingerprint})
    return assets


def worker_binding(manifest, arm, gpu):
    return history.digest({"manifest": manifest, "arm": arm, "gpu": gpu})


def worker(arm, gpu, lease, parent):
    run.verify_worker_lease(RUNS, lease)

    def watch_parent():
        os.read(parent, 1)
        os._exit(72)

    Thread(target=watch_parent, daemon=True).start()
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    manifest = diagnose.read(OUTPUT / "experiment.json")
    for entry in manifest["code"]["files"]:
        diagnose.verify(entry)
    diagnose.verify(manifest["disk_budget"])
    diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT)
    paths = {key: diagnose.verify(entry) for key, entry in manifest["assets"].items()}
    context = data.load_panel(paths)
    if history.digest(context.plan) != manifest["plan_sha256"] or context.bundleHash != manifest["bundle_sha256"]:
        raise ValueError("The frozen probe changed")
    checkpoint = diagnose.verify(manifest["parent"]["checkpoint"])
    binding = worker_binding(manifest, arm, gpu)
    provider = None
    with ExitStack() as stack:
        def generate(prompt):
            nonlocal provider
            if provider is None:
                runtime, provider = diagnose.student_provider(checkpoint, manifest["assets"], gpu)
                stack.callback(runtime.close)
                if runtime.step != PARENT_STEP or runtime.tokenizer_sha256 != manifest["assets"]["tokenizer"]["sha256"]:
                    raise ValueError("Loaded checkpoint step or tokenizer differs")
            return provider(prompt)

        evaluate_shard(context, OUTPUT / arm / f"gpu-{gpu}.jsonl", arm, gpu, binding, generate)


def launch(arm, lease):
    read_fd, write_fd = os.pipe()
    processes = []
    try:
        for gpu in range(GPUS):
            command = [sys.executable, "-Bu", __file__, "--worker", arm, str(gpu), str(lease), str(read_fd)]
            processes.append(subprocess.Popen(command, cwd=ROOT, pass_fds=(lease, read_fd)))
        while True:
            codes = [child.poll() for child in processes]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"{arm} worker failed: {codes}. Repeat the same command to resume.")
            if all(code == 0 for code in codes):
                break
            sleep(.25)
    finally:
        os.close(write_fd)
        os.close(read_fd)
        for child in processes:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)


def paired_probability(gains, losses):
    """Two-sided exact McNemar test, conditional on the number of discordant pairs."""
    discordant = gains + losses
    tail = sum(comb(discordant, k) for k in range(min(gains, losses) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def conservative_paired_interval(gains, losses, pairs):
    """Simultaneous 95% bounds on P(gain) - P(loss) across independent sampled roots."""
    def upper(successes):
        if successes == pairs:
            return 1.0
        low, high = 0.0, 1.0
        for _ in range(52):
            rate = (low + high) / 2
            cumulative = sum(comb(pairs, k) * rate**k * (1 - rate)**(pairs-k) for k in range(successes + 1))
            if cumulative > 0.05 / 4:
                low = rate
            else:
                high = rate
        return high

    return [1 - upper(pairs - gains) - upper(losses), upper(gains) - 1 + upper(pairs - losses)]


def summarize(context, manifest, output):
    ordered = [r["case_id"] for r in context.plan]
    roots = {r["bootstrap_family_id"] for r in context.plan}
    if len(roots) != len(ordered) or len(ordered) != len(set(ordered)):
        raise ValueError("The primary paired comparison requires one target per distinct scenario root")
    scores = {}
    paired = {}
    harness = createActualHistoryHarness(api())
    for arm in ARMS:
        paths = [output / arm / f"gpu-{i}.jsonl" for i in range(GPUS)]
        saved = diagnose.merged_rows(paths, ordered)
        for row, receipt in zip(context.plan, saved, strict=True):
            binding = worker_binding(manifest, arm, shardOf(row, GPUS))
            if (receipt["generation"].get("diagnostic_worker_sha256") != binding
                    or receipt["bundle_sha256"] != context.bundleHash
                    or receipt["bootstrap_family_id"] != row["bootstrap_family_id"]):
                raise ValueError(f"Observation binding mismatch at {row['case_id']}")
            if receipt["generation"].get("error"):
                raise ValueError(f"Generation failed at {row['case_id']}")
        paired[arm] = {r["case_id"]: r for r in saved}
        scores[arm] = {"scores": harness.summarize(context.plan, saved),
                       "observations": [diagnose.record(path) for path in paths]}
    result = contrast(paired["control"], paired["indexed"])
    blocks = {}
    for row in context.plan:
        block = blocks.setdefault(row["design_block"], {"cases": 0, "gains": 0, "losses": 0})
        cid = row["case_id"]
        delta = int(is_pass(paired["indexed"][cid])) - int(is_pass(paired["control"][cid]))
        block["cases"] += 1
        block["gains"] += int(delta == 1)
        block["losses"] += int(delta == -1)
    result["by_design_block"] = blocks
    counts = result["by_policy_and_call_count"]["all"]
    gains, losses = counts.get("gain", 0), counts.get("loss", 0)
    result["exact_two_sided_mcnemar_p"] = paired_probability(gains, losses)
    result["conservative_paired_95_interval"] = conservative_paired_interval(gains, losses, len(ordered))
    return {
        "status": "complete", "release_ready": False, "independent_answer_review": False,
        "optimizer_updates": 0, "step": PARENT_STEP, "checkpoint": manifest["parent"]["checkpoint"],
        "manifest_sha256": history.digest(manifest), "arms": scores, "indexed_minus_control": result,
    }


def show(result):
    for name, arm in result["arms"].items():
        score = arm["scores"]
        print(f"{name}: answer+state {score['supported']['passed']}/{score['supported']['planned']}, "
              f"critical {score['critical_detected']}, unresolved {score['critical_review_required']}")
    paired = result["indexed_minus_control"]
    counts = paired["by_policy_and_call_count"]["all"]
    ci = paired["family_bootstrap_95_interval"]
    conservative = paired["conservative_paired_95_interval"]
    low, high = paired["net_bounds_with_unresolved"]
    print(f"Indexed minus control: {counts.get('gain', 0)} gains, {counts.get('loss', 0)} losses "
          f"across {paired['bootstrap_families']} authored roots; "
          f"{100 * paired['net_gains'] / paired['cases']:+.1f} pp. "
          f"Root-bootstrap 95% interval [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}] pp; "
          f"conservative paired 95% interval [{100*conservative[0]:+.1f}, {100*conservative[1]:+.1f}] pp; "
          f"exact paired p={paired['exact_two_sided_mcnemar_p']:.3g}.")
    print(f"New automatic critical flags: {len(paired['new_automatic_critical'])}; "
          f"unresolved sensitivity [{low:+d}, {high:+d}] net cases. Fixed-prefix engineering probe.")
    print(f"Report: {OUTPUT / 'result.json'}")


def freeze(assets, context, output):
    origin, _ = source(assets)
    files = set(runtime_sources(ROOT)) | {
        "history_probe.py", "history_probe_data.py", "history_prompt_abc.py", "history_prompt_formats.py",
        "history.py", "ledger.py", "diagnose.py", "finish_history.py", "model.py", "run.py", "transfer_run.py",
        "diagnostics/student_evidence.py", "reference_model.py", "requirements.txt", "cluster",
    }
    code = ledger.code_record(ROOT, sorted(files))
    path = output / "experiment.json"
    if path.exists():
        frozen = diagnose.read(path)["code"]
        if code["files"] == frozen["files"]:
            code = frozen
    return diagnose.immutable(path, {
        "schema": 1, "name": NAME, "arms": list(ARMS), "parent": origin,
        "assets": {k: v[1] for k, v in assets.items()}, "code": code,
        "runtime": run.four_gpu_identity(), "disk_budget": diagnose.record(diagnose.ACTIVE_BUDGET.path),
        "plan_sha256": history.digest(context.plan), "bundle_sha256": context.bundleHash,
        "primary": "paired complete answer and state; indexed minus control; one target per scenario root",
        "cases_per_arm": len(context.plan), "domain_tools": 97,
        "decoding": {"strategy": "greedy", "context_tokens": 32768, "max_new_tokens": 512},
    })


def execute(assets, context):
    diagnose.directory(Path("runs"))
    with ledger.execution_lease(RUNS) as lease:
        output = diagnose.directory(Path("runs") / NAME)
        terminal = output / "result.json"
        manifest_path = output / "experiment.json"
        if terminal.is_symlink() or manifest_path.is_symlink():
            raise ValueError("Experiment output cannot be redirected")
        if terminal.exists():
            manifest = diagnose.read(manifest_path)
            if history.digest(context.plan) != manifest["plan_sha256"] or context.bundleHash != manifest["bundle_sha256"]:
                raise ValueError("Current panel differs from the completed probe")
            result = summarize(context, manifest, output)
            if result != diagnose.read(terminal):
                raise ValueError("The completed report no longer reproduces from its saved receipts")
            show(result)
            return
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(output, create=True)
        try:
            manifest = freeze(assets, context, output)
            for arm in ARMS:
                diagnose.directory(output.relative_to(ROOT) / arm)
                print(f"{arm}: checkpoint {PARENT_STEP}; {len(context.plan)} roots on four V100s", flush=True)
                launch(arm, lease)
            result = summarize(context, manifest, output)
            diagnose.publish_json(terminal, result)
            show(result)
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpus", type=int, choices=(GPUS,))
    group.add_argument("--check", action="store_true", help="Verify case labels, tools and prompt lengths on CPU")
    group.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            arm, gpu, lease, parent = args.worker
            if arm not in ARMS or not 0 <= int(gpu) < GPUS:
                raise ValueError("Unknown condition or GPU")
            worker(arm, int(gpu), int(lease), int(parent))
        else:
            assets = assets_for_probe(args.check)
            paths = {name: pair[0] for name, pair in assets.items()}
            context = data.load_panel(paths)
            data.check_panel(context, paths["tokenizer"])
            if not args.check:
                execute(assets, context)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
