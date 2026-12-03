"""Compare saved FunctionGemma decisions with Qwen on the student's actual history."""

import argparse
from contextlib import nullcontext
import fcntl
import os
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep

import diagnose
import ledger
import reference_model
import run
import scenario_compare as scenario
from diagnostics import paired_qwen_runtime as teacher
from diagnostics import paired_teacher_cases as cases
from diagnostics import paired_teacher_report as report
from eval_tools.io import digest, require
from evaluation.functiongemma import decodeCalls
from evaluation.schema import ContractError
from private_runtime import ROOT, private_directory
from qualify_reference import writable_file


NAME = "paired-teacher-qwen4b-v1"
RUNS = ROOT / "runs"
OUTPUT = RUNS / NAME
FIRST_COMMIT = "18babcf25537685d9a0808a384cc1d6dfc16efa3"
# Digest of the sorted protocol source records in the first published comparison.
FIRST_FILES_SHA256 = "ec94b79916aba7acc4da1a1a3d8acaf5e617bccafc3e2c87b3abb6e46814d14d"
MEMFD_MANIFEST = "experiment-memfd.json"
FILES = ("paired_teacher.py", "diagnostics/paired_teacher_cases.py", "diagnostics/paired_teacher_report.py",
         "diagnostics/paired_qwen_runtime.py", "diagnostics/inspect_qwen_failures.py",
         "diagnostics/student_errors.py", "diagnostics/qwen_case_details.py", "qualify_reference.py",
         "qwen_transport.py")


def protocol(panel, source):
    require(len(panel.registry.tools) == 97 and len(panel.plan) == 3712
            and sum(bool(row["primary"]) for row in panel.plan) == 1024, "Unexpected reference panel")
    files = {f["path"]: f for f in scenario.implementation()["files"]}
    files.update((name, ledger.file_record(ROOT / name, relative_to=ROOT)) for name in FILES)
    return {"protocol": NAME, "source": source, "teacher": teacher.expected_receipt(),
            "registry_sha256": panel.registry.fingerprint(), "functions": 97, "turns": len(panel.plan),
            "history": "before each saved new decision", "files": [files[key] for key in sorted(files)]}


def budget(create=False):
    return diagnose.DiskBudget(OUTPUT, create=create, cache_roots=(*reference_model.CACHE_ROOTS, teacher.CACHE_ROOT))


def outcome(observation, *, transport_error=None):
    generation = observation["generation"]
    calls = None
    if generation["complete"]:
        try:
            calls = decodeCalls(generation["raw_text"])
        except ContractError:
            pass
    error = observation["after"]["exchanges"][-1].get("error_code")
    return report.compact_outcome(observation, calls=calls, allowed_batches=observation["expected_model_call_batches"],
                                  error_code=error, transport_error=transport_error)


def score_case(panel, harness, case, raw, tokenizer, binding):
    teacher.verify_generation(raw, prompt=case.prompt, tokenizer=tokenizer)
    generation = {"provider_kind": "qwen3-4b-hermes", "complete": raw["complete"], "error": raw.get("error"),
                  "raw_text": raw["native_text"] if raw["complete"] else raw["raw_text"],
                  "raw_ids": raw["raw_token_ids"], "finish_reason": raw["finish_reason"]}
    comparison = scenario.full_observation(panel, harness, case.row, case.before, case.resolved, case.prompt, generation)
    return {"case_id": case.row["case_id"], "binding": binding, "prompt_sha256": case.student["prompt_sha256"],
            "history_sha256": case.student["before_visible_history_sha256"], "generation": raw,
            "new": outcome(case.student), "qwen": outcome(comparison, transport_error=raw["transport_error"])}


def evaluate_shard(panel, source, gpu, path, tokenizer, generate, binding):
    saved = diagnose.recover_jsonl(writable_file(path))
    planned = sum(scenario.shardOf(row, 4) == gpu for row in panel.plan)
    require(len(saved) <= planned, "Extra saved teacher answers")
    harness = scenario.scenario_dev.make_harness(scenario.api())
    print(f"[Qwen GPU {gpu}] {len(saved)}/{planned} saved", flush=True)
    count = 0
    first_saved_at = None
    with path.open("ab") as journal:
        for index, case in enumerate(cases.iter_shard(panel, source, gpu)):
            previous = saved[index] if index < len(saved) else None
            if previous is not None:
                require(previous["case_id"] == case.row["case_id"] and previous["binding"] == binding,
                        "Saved case order or teacher identity changed")
                raw = previous["generation"]
            else:
                raw = generate(case.prompt)
            row = score_case(panel, harness, case, raw, tokenizer, binding)
            if previous is None:
                diagnose.append_observation(journal, row)
                new_count = index + 1 - len(saved)
                if new_count == 1:
                    first_saved_at = monotonic()
                if new_count == 1 or new_count % 25 == 0 or index + 1 == planned:
                    eta = ""
                    if new_count >= 25:
                        seconds_per_case = (monotonic() - first_saved_at) / (new_count - 1)
                        hours = (planned - index - 1) * seconds_per_case / 3600
                        eta = f" (~{hours:.1f} h left on this GPU)"
                    print(f"[Qwen GPU {gpu}] DEV {index + 1}/{planned}{eta}", flush=True)
            else:
                require(row == previous, f"Saved teacher answer no longer replays at {row['case_id']}")
            count += 1
    require(count == planned, "Incomplete student source shard")
    return {"binding": binding, "count": count, "file": ledger.file_record(path, relative_to=ROOT)}


def shard_paths(gpu):
    return tuple(writable_file(OUTPUT / f"gpu-{gpu}.{ext}") for ext in ("jsonl", "json"))


def select_manifest(recipe, completed):
    original = writable_file(OUTPUT / "experiment.json")
    revision = writable_file(OUTPUT / MEMFD_MANIFEST)
    if not original.exists():
        require(not revision.exists() and not completed, "Missing original teacher manifest")
        teacher.check_weight_storage()
        manifest = {"protocol": recipe, "hardware": run.four_gpu_identity(),
                    "dependencies": teacher.check_dependencies(),
                    "implementation": ledger.code_record(ROOT, ["paired_teacher.py"])}
        return diagnose.immutable(original, manifest)

    saved = diagnose.read(original)
    if saved["protocol"] == recipe:
        require(not revision.exists(), "Unexpected teacher recovery manifest")
        return saved
    old_files = saved["protocol"].get("files", [])
    require(saved.get("implementation", {}).get("git_commit") == FIRST_COMMIT
            and digest(old_files) == FIRST_FILES_SHA256, "Unrecognized earlier teacher implementation")
    archived = {r["path"]: r for r in old_files}
    allowed = {"paired_teacher.py", "diagnostics/paired_qwen_runtime.py"}
    prior_files = [archived[r["path"]] if r["path"] in allowed else r for r in recipe["files"]]
    require(saved["implementation"].get("files") == [archived["paired_teacher.py"]]
            and saved["protocol"] == {**recipe, "files": prior_files},
            "Experiment inputs or implementation changed")
    parent = digest(saved)
    if revision.exists():
        current = diagnose.read(revision)
        require(current["protocol"] == recipe and current.get("original_manifest_sha256") == parent
                and current["hardware"] == saved["hardware"] and current["dependencies"] == saved["dependencies"],
                "Teacher recovery manifest changed")
        return current
    if completed:
        return saved
    for gpu in range(4):
        journal, receipt = shard_paths(gpu)
        require(not receipt.exists() and (not journal.exists() or journal.stat().st_size == 0),
                "The earlier teacher run already has evidence; resume it with its original revision")
    teacher.check_weight_storage()
    current = {**saved, "original_manifest_sha256": parent, "protocol": recipe,
               "implementation": ledger.code_record(ROOT, ["paired_teacher.py"])}
    return diagnose.immutable(revision, current)


def shard_binding(manifest, gpu):
    return digest([digest(manifest), gpu])


def verify_shard(manifest, panel, gpu):
    path, receipt = shard_paths(gpu)
    expected = {"binding": shard_binding(manifest, gpu),
                "count": sum(scenario.shardOf(row, 4) == gpu for row in panel.plan),
                "file": ledger.file_record(path, relative_to=ROOT)}
    require(diagnose.read(receipt) == expected, f"Completed teacher shard {gpu} changed")
    return expected


def worker(args):
    run.verify_worker_lease(RUNS, args.lease_fd)
    def watch_parent():
        os.read(args.parent_fd, 1)
        os._exit(72)
    Thread(target=watch_parent, daemon=True).start()
    diagnose.ACTIVE_BUDGET = budget()
    revised = writable_file(OUTPUT / MEMFD_MANIFEST)
    manifest = diagnose.read(revised if revised.exists() else OUTPUT / "experiment.json")
    recipe = manifest["protocol"]
    panel = scenario.scenario_dev.load_panel()
    require(panel.bundleHash == recipe["source"]["bundle_sha256"], "Worker DEV changed")
    require(teacher.check_dependencies() == manifest["dependencies"], "Worker packages changed")
    tokenizer = teacher.load_tokenizer(recipe["teacher"], root=ROOT)
    runtime = None

    def generate(prompt):
        nonlocal runtime
        require(args.weights_fd is not None, "A new teacher answer requires the authenticated weights")
        if runtime is None:
            try:
                teacher.preflight_prompt(prompt, tokenizer)
            except reference_model.ReferenceContextOverflow as error:
                return teacher.overflow_record(prompt, tokenizer, error)
            require(run.configure_parallel_numerics() == manifest["hardware"]["numerics"], "Numerics changed")
            with writable_file(OUTPUT / ".load.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                runtime = teacher.Runtime(recipe["teacher"], f"cuda:{args.worker}", weights_fd=args.weights_fd)
        try:
            return runtime.generate_record(prompt)
        except reference_model.ReferenceContextOverflow as error:
            return teacher.overflow_record(prompt, tokenizer, error)

    path, receipt = shard_paths(args.worker)
    proof = evaluate_shard(panel, recipe["source"], args.worker, path, tokenizer, generate,
                           shard_binding(manifest, args.worker))
    diagnose.immutable(receipt, proof)


def launch(gpus, lease, weights):
    read_fd, write_fd = os.pipe()
    processes = []
    try:
        for gpu in gpus:
            argv = [sys.executable, "-Bu", str(ROOT / "paired_teacher.py"), "--worker", str(gpu),
                    "--lease-fd", str(lease), "--parent-fd", str(read_fd)]
            fds = (lease, read_fd)
            if weights is not None:
                argv.extend(["--weights-fd", str(weights)])
                fds += (weights,)
            processes.append(subprocess.Popen(argv, pass_fds=fds))
        while True:
            codes = [p.poll() for p in processes]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Teacher workers {gpus} returned {codes}. Repeat the command to resume.")
            if all(code == 0 for code in codes):
                break
            sleep(0.5)
    finally:
        os.close(write_fd)
        os.close(read_fd)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def collect(manifest, panel):
    shards, pairs = [], []
    for gpu in range(4):
        proof = verify_shard(manifest, panel, gpu)
        shards.append(proof)
        order = [row["case_id"] for row in panel.plan if scenario.shardOf(row, 4) == gpu]
        for case_id, saved in zip(order, diagnose.rows(shard_paths(gpu)[0]), strict=True):
            require(saved["binding"] == proof["binding"] and saved["case_id"] == case_id, "Stale paired receipt")
            pairs.append({key: saved[key] for key in ("case_id", "new", "qwen")})
    comparison = report.summarize(panel.plan, pairs)
    original = manifest["protocol"]["source"]["scores"]
    for group, values in comparison["cohorts"].items():
        require((values["planned"], values["models"]["new"]["passed"])
                == (original[group]["planned"], original[group]["passed"]), f"Original {group} counts differ")
    student = comparison["all_turns"]["models"]["new"]
    require(student["critical_detected"] == original["critical_detected"]
            and student["unresolved"] == original["critical_review_required"], "Original critical or review counts differ")
    return {"status": "complete", "protocol": NAME, "experiment_sha256": digest(manifest), "shards": shards,
            "comparison": comparison}


def execute(report_only=False):
    with ledger.execution_lease(RUNS) as lease:
        print("Verifying completed scenario DEV and saved student decisions.", flush=True)
        panel, source = cases.load_source()
        recipe = protocol(panel, source)
        if report_only and not (OUTPUT / "result.json").is_file():
            raise RuntimeError("The paired comparison has no completed report")
        private_directory(ROOT, OUTPUT.relative_to(ROOT))
        diagnose.ACTIVE_BUDGET = budget(create=True)
        try:
            result_path = writable_file(OUTPUT / "result.json")
            manifest = select_manifest(recipe, result_path.exists())
            if not result_path.exists():
                missing, need_weights = [], False
                for gpu in range(4):
                    journal, receipt = shard_paths(gpu)
                    if receipt.exists():
                        verify_shard(manifest, panel, gpu)
                    else:
                        missing.append(gpu)
                        count = len(diagnose.recover_jsonl(journal))
                        total = sum(scenario.shardOf(row, 4) == gpu for row in panel.plan)
                        require(count <= total, "Teacher journal exceeds the student shard")
                        need_weights |= count < total
                if missing:
                    if need_weights:
                        teacher.check_weight_storage()
                        require(run.four_gpu_identity() == manifest["hardware"], "Four-GPU runtime changed")
                    def admit(size):
                        with diagnose.ACTIVE_BUDGET.writing(size):
                            pass
                    receipt = teacher.prepare_reference(root=ROOT, admit_download=admit)
                    require(receipt == recipe["teacher"], "Teacher identity changed")
                    if need_weights:
                        print("Loading the 1.89 GB teacher into shared host RAM for four GPU workers.", flush=True)
                    storage = teacher.open_weights(receipt) if need_weights else nullcontext(None)
                    with storage as weights:
                        launch(missing, lease, weights)
            result = collect(manifest, panel)
            diagnose.immutable(result_path, result)
            report.print_summary(result["comparison"])
            print(f"Report: {result_path}")
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=[4], default=4)
    parser.add_argument("--report", action="store_true", help="verify and print the completed CPU report")
    for flag in ("worker", "lease-fd", "parent-fd", "weights-fd"):
        parser.add_argument("--" + flag, type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        execute(args.report)
    else:
        require(args.worker in range(4) and args.parent_fd is not None and args.lease_fd is not None,
                "Expected a coordinator-launched worker")
        worker(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}")
