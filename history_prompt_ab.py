"""Compare two history representations on one saved FunctionGemma checkpoint."""

import argparse
from collections import Counter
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
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, loadPanel, shardOf, summarize
from eval_tools.io import digest
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from evaluation.explicit_history import explicit_history
from evaluation.history_train import renderPrompt
from evaluation.schema import js_json
from source_provenance import runtime_sources
from transfer_run import PARENT_STEP, source


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
NAME = "history-prompt-ab-v1"
OUTPUT = RUNS / NAME
ARMS = ("control", "explicit")
GPUS = 4
DOMAIN_TOOLS = 97
USER_TURN = "<end_of_turn>\n<start_of_turn>user\n"
TABLE_INSTRUCTION = (
    "The table indexes the actual history below. Exchange IDs identify displayed replies, including errors. "
    "Answer IDs identify scientific subanswers. Use the recorded relationships to distinguish an original "
    "answer, its revision, and a quotation. Only active_pending lists current clarification targets. "
    "Choose a reference from the actual records based on the user's request. "
    "Follow the existing function contract and keep every requested obligation."
)


def render(registry, core, before, question, arm):
    prompt = renderPrompt(registry, core, before, question)
    if arm not in ARMS:
        raise ValueError(f"Unknown prompt arm: {arm}")
    if arm == "control" or not before["exchanges"]:
        return prompt
    prefix, separator, user = prompt.partition(USER_TURN)
    if not separator or USER_TURN in user:
        raise ValueError("Unexpected native user-turn boundary")
    table = js_json(explicit_history(before)).replace("<", r"\u003c")
    return f"{prefix}\n\n{TABLE_INSTRUCTION}\nActual history index: {table}{separator}{user}"


def evaluate_shard(context, path, arm, gpu, binding, generate):
    if path.is_symlink():
        raise ValueError(f"Observation path is a symlink: {path}")
    planned = [row for row in context.plan if shardOf(row, GPUS) == gpu]
    saved = diagnose.recover_jsonl(path)
    if len(saved) > len(planned):
        raise ValueError("The saved shard is longer than its plan")
    core = api()
    harness = createActualHistoryHarness(core)
    sessions = {}
    with path.open("ab") as stream:
        for index, row in enumerate(planned):
            dialogue = row.get("dialogue_id")
            key = (row["panel"], dialogue) if dialogue else None
            before = sessions.get(key) or harness.initial(context.registry, row)
            resolved = harness.resolve(row, before)
            prompt = render(context.registry, core, before, resolved["question"], arm)
            previous = saved[index] if index < len(saved) else None
            if previous is None:
                generation = {**generate(prompt), "diagnostic_worker_sha256": binding}
            else:
                generation = previous["generation"]
            if generation.get("diagnostic_worker_sha256") != binding:
                raise ValueError("Observation belongs to another arm, GPU or checkpoint")
            if generation.get("error") not in (None, "context_overflow"):
                raise RuntimeError(f"Provider failed at {row['case_id']}; saved prefix is resumable")
            if "input_sha256" in generation and generation["input_sha256"] != digest(prompt):
                raise ValueError("Provider input differs from the scored prompt")
            observation = full_observation(context, harness, row, before, resolved, prompt, generation)
            receipt = compactObservation(observation)
            if previous is None:
                diagnose.append_observation(stream, receipt)
                if index == len(saved) or (index + 1) % 25 == 0:
                    print(f"[{arm} GPU {gpu}] DEV {index + 1}/{len(planned)}", flush=True)
            elif history.canonical(previous) != history.canonical(receipt):
                raise ValueError(f"Saved observation no longer reproduces: {row['case_id']}")
            if key:
                sessions[key] = observation["after"]
    return len(planned)


def open_panel(assets):
    context = loadPanel(assets["registry"], assets["history_dev"])
    core = api()
    initial = core.createSession(context.registry, {"dialogueVersion": 2, "sessionId": NAME})
    declared = {tool["name"] for tool in context.registry.tools}
    available = {tool["name"] for tool in core.modelTools(context.registry, initial["semantic"], [])}
    if len(declared) != DOMAIN_TOOLS or not declared <= available:
        raise ValueError("The full 97-function domain contract is required")
    return context


def worker(arm, gpu, lease, parent):
    run.verify_worker_lease(RUNS, lease)

    def watch_parent():
        os.read(parent, 1)
        os._exit(72)

    Thread(target=watch_parent, daemon=True).start()
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    manifest = diagnose.read(OUTPUT / "experiment.json")
    diagnose.verify(manifest["disk_budget"])
    diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT)
    paths = {name: diagnose.verify(record) for name, record in manifest["assets"].items()}
    checkpoint = diagnose.verify(manifest["parent"]["checkpoint"])
    context = open_panel(paths)
    if context.bundleHash != manifest["bundle_sha256"]:
        raise ValueError("DEV changed after the comparison was frozen")
    binding = history.digest({"manifest": manifest, "arm": arm, "gpu": gpu})
    runtime = provider = None

    def generate(prompt):
        nonlocal runtime, provider
        if provider is None:
            runtime, provider = diagnose.student_provider(checkpoint, manifest["assets"], gpu)
            if runtime.step != PARENT_STEP or runtime.tokenizer_sha256 != manifest["assets"]["tokenizer"]["sha256"]:
                raise ValueError("The worker loaded a different checkpoint step or tokenizer")
        return provider(prompt)

    try:
        count = evaluate_shard(context, OUTPUT / arm / f"gpu-{gpu}.jsonl", arm, gpu, binding, generate)
        print(f"[{arm} GPU {gpu}] {count} observations verified", flush=True)
    finally:
        if runtime is not None:
            runtime.close()


def launch(arm, lease):
    parent, signal = os.pipe()
    processes = []
    try:
        for gpu in range(GPUS):
            command = [sys.executable, "-Bu", __file__, "--worker", arm, str(gpu), str(lease), str(parent)]
            processes.append(subprocess.Popen(command, cwd=ROOT, pass_fds=(lease, parent)))
        while True:
            codes = [process.poll() for process in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"{arm} worker failed: {codes}. Repeat the same command to resume.")
            if all(code == 0 for code in codes):
                return
            sleep(0.25)
    finally:
        os.close(signal)
        os.close(parent)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def collect(context, arm):
    paths = [OUTPUT / arm / f"gpu-{gpu}.jsonl" for gpu in range(GPUS)]
    rows = diagnose.merged_rows(paths, [row["case_id"] for row in context.plan])
    if history.infrastructure_failures(rows):
        raise RuntimeError("Infrastructure failures prevent a complete comparison")
    scores = summarize(context.data, rows)
    failures = Counter(row["generation"].get("error") or row["generation"].get("finish_reason") for row in rows)
    return {row["case_id"]: row for row in rows}, {
        "scores": scores, "generation_outcomes": dict(sorted((k, v) for k, v in failures.items() if k)),
        "observations": [diagnose.record(path) for path in paths],
    }


def comparison(control, explicit):
    interval = history.paired_bootstrap(control, explicit)
    pairs = [(row, explicit[case_id]) for case_id, row in control.items()
             if row["panel"] == "closed_loop" and row["cohort"] == "supported"]

    def passed(row):
        return row["success"] is True and row["critical_status"] == "none_observed"
    counts = Counter((passed(a), passed(b)) for a, b in pairs)
    wins, losses = counts[False, True], counts[True, False]
    return {"planned": len(pairs), "gains": wins, "losses": losses,
            "difference": (wins - losses) / len(pairs), "family_bootstrap_95_ci": interval}


def print_report(result):
    for arm in ARMS:
        summary = result["arms"][arm]["scores"]["summary"]
        metrics = ", ".join(f"{key} {summary[key]['passed']}/{summary[key]['planned']}"
                            for key in ("supported", "whole_dialogues", "outside_scope"))
        print(f"{arm}: {metrics}, critical {summary['critical_detected']}, "
              f"unresolved {summary['critical_review_required']}")
    delta = result["paired"]
    interval = delta["family_bootstrap_95_ci"]
    print(f"Explicit minus control: {100 * delta['difference']:+.2f} pp "
          f"(95% family CI {100 * interval['lower']:+.2f} to {100 * interval['upper']:+.2f}; "
          f"gains {delta['gains']}, losses {delta['losses']})")
    print(f"Report: {OUTPUT / 'result.json'}")


def execute(assets, context):
    diagnose.directory(Path("runs"))
    with ledger.execution_lease(RUNS) as lease:
        diagnose.directory(Path("runs") / NAME)
        existing = OUTPUT / "result.json"
        if existing.exists():
            result = diagnose.read(existing)
            if result["manifest_sha256"] != history.digest(diagnose.read(OUTPUT / "experiment.json")):
                raise ValueError("Report belongs to a different comparison")
            for arm in result["arms"].values():
                for entry in arm["observations"]:
                    diagnose.verify(entry)
            print_report(result)
            return
        origin, _ = source(assets)
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT, create=True)
        try:
            files = sorted(set(runtime_sources(ROOT)) | {
                "history_prompt_ab.py", "diagnose.py", "history.py", "run.py", "model.py", "ledger.py",
                "transfer_run.py", "diagnostics/student_evidence.py", "requirements.txt", "cluster",
            })
            manifest = diagnose.immutable(OUTPUT / "experiment.json", {
                "schema": 1, "parent": origin,
                "assets": {k: assets[k][1] for k in ("base", "tokenizer", "registry", "history_dev")},
                "bundle_sha256": context.bundleHash, "cases_per_arm": len(context.plan), "domain_tools": DOMAIN_TOOLS,
                "arms": list(ARMS), "runtime": run.four_gpu_identity(), "code": ledger.code_record(ROOT, files),
                "disk_budget": diagnose.record(diagnose.ACTIVE_BUDGET.path),
                "decoding": {"strategy": "greedy", "context_tokens": 32768, "max_new_tokens": 512},
                "primary": "closed-loop exact supported answer and state",
            })
            pairs, arms = {}, {}
            for arm in ARMS:
                diagnose.directory(Path("runs") / NAME / arm)
                print(f"{arm}: step {PARENT_STEP}, {len(context.plan)} DEV cases on four V100s", flush=True)
                launch(arm, lease)
                pairs[arm], arms[arm] = collect(context, arm)
            result = {"status": "complete", "release_ready": False, "optimizer_updates": 0,
                      "manifest_sha256": history.digest(manifest),
                      "checkpoint": origin["checkpoint"], "step": PARENT_STEP,
                      "arms": arms, "paired": comparison(pairs["control"], pairs["explicit"])}
            diagnose.publish_json(existing, result)
            print_report(result)
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=(GPUS,))
    parser.add_argument("--check", action="store_true", help="Verify the frozen DEV and 97-function contract on CPU")
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker:
            arm, gpu, lease, parent = args.worker
            if arm not in ARMS or int(gpu) not in range(GPUS):
                raise ValueError("Invalid comparison worker")
            worker(arm, int(gpu), int(lease), int(parent))
            return
        if not args.check and args.gpus != GPUS:
            parser.error("Pass --gpus 4 or --check")
        _, _, assets = history.load(run)
        context = open_panel({name: entry[0] for name, entry in assets.items()})
        if args.check:
            print(f"Verified {len(context.plan)} DEV cases and all {DOMAIN_TOOLS} domain functions.")
        else:
            execute(assets, context)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
