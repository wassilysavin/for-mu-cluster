"""Train the scenario curriculum once and compare three checkpoints on fresh dialogues."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
import os
import stat
from pathlib import Path
from threading import Event, RLock
from time import time
from types import SimpleNamespace

import diagnose
from diagnostics import inspect_week_comparison, new_fit_workers, student_evidence
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, shardOf
from eval_tools.io import digest
from evaluation import api
from evaluation.history_train import renderPrompt
import history
import ledger
from private_runtime import private_directory
import run
from source_provenance import runtime_sources
from training import scenario_dev, scenario_rollout, scenario_train
from transfer_run import check_header
import week_compare as week


ROOT = run.ROOT
RUNS = ROOT / "runs"
NAME = "scenario-curriculum-v1"
OUTPUT = RUNS / NAME
START, UPDATES = 7991, 4044
END = START + UPDATES
MODELS = {"parent": START, "weekly-full": END, "new": END}
DEV = ROOT / "assets/scenario-dev-v1.json"
TRAIN = ROOT / "assets/scenario-train-v1.jsonl"
HOURS = 168


def file_info(path):
    return ledger.file_record(student_evidence.checked_path(ROOT, path), relative_to=ROOT)


def verified(entry):
    return student_evidence.verify(ROOT, ROOT / entry["path"], entry)


def saved_sources(assets):
    directory = RUNS / week.NAME
    result = inspect_week_comparison.load_report(ROOT)
    manifest = student_evidence.read(ROOT, directory / "experiment.json")
    origin = manifest["origin"]
    full = result["models"]["full"]["checkpoint"]
    expected_path = RUNS / f"{week.NAME}-full" / f"checkpoint-step-{END}.safetensors"
    prior_run = student_evidence.read(ROOT, expected_path.parent / "run.json")
    parent = origin["checkpoint"]
    previous = student_evidence.read(ROOT, verified(origin["source_result"]))
    if (origin["name"] != "treatment-1729" or origin["step"] != START
            or previous["pairs"][0]["treatment"]["checkpoint"] != parent
            or parent != manifest["initial_checkpoint"] or result["models"]["baseline"]["checkpoint"] != parent
            or manifest["architecture"] != prior_run["identity"]["architecture"]
            or manifest["updates_per_arm"] != UPDATES or manifest["seed"] != week.SEED
            or manifest["exposure"]["full"]["presentations"] != UPDATES * 4
            or manifest["exposure"]["full"]["distinct_cases"] != 16174
            or prior_run["run_id"] != expected_path.parent.name
            or any(assets[key][1] != manifest[key] for key in ("base", "tokenizer"))
            or prior_run["identity"]["initial_checkpoint"] != parent
            or prior_run["identity_sha256"] != history.digest(prior_run["identity"])
            or prior_run["identity_sha256"] != manifest["identities"]["full"]
            or verified(full) != expected_path):
        raise ValueError("Saved weekly control or parent does not match the completed weekly protocol")
    old_model = student_evidence.inventory(manifest["code"]["files"])["model.py"]
    verified(old_model)
    check_header(verified(parent), START, origin["lineage"])
    check_header(expected_path, END, {"identity_sha256": prior_run["identity_sha256"],
                                    "initial_checkpoint_sha256": parent["sha256"]})
    return origin, full, prior_run["identity"], manifest["exposure"]["full"]


def inherited_quota_room(previous):
    """Count existing experiment artifacts once; physical free space is checked only before writes."""
    run_names = ("semantic-transfer-v1*", "new-train-fit-v1", "week-train-volume-v2*",
                 "history-prompt-ab-v1", "history-prompt-abc-v1", "history-probe-v1")
    source_patterns = (
        "transfer*.py", "tests/test_transfer*.py", "assets/transfer*", "*new*fit*.py",
        "data_tools/*.py", "eval_tools/*.py", "evaluation/*.py", "training/*.py", "diagnostics/*.py",
        "inspect_transfer.py", "tests/test_inspect_transfer.py", "tests/test_saved_transfer.py",
        "week_compare.py", "assets/week-train-v1.jsonl", "assets/week-train-v2.jsonl",
        "history_prompt*.py", "history_probe*.py", "assets/history-probe-v1.json", "assets/targeted-*",
        "scenario_compare.py", "assets/scenario-train-v1.jsonl", "assets/scenario-dev-v1.json",
        "tests/test_scenario*.py", "tests/test_history_probe*.py", "tests/test_history_prompt*.py",
    )
    sources = {path for pattern in source_patterns for path in ROOT.glob(pattern) if path.is_file()}
    allocation = {}
    for path in sources:
        allocation[path] = diagnose.allocation(student_evidence.checked_path(ROOT, path))
    for pattern in run_names:
        for directory in RUNS.glob(pattern):
            if directory != previous.output:
                student_evidence.checked_path(ROOT, directory)
                allocation.update(diagnose.inventory(directory))
    unique = {(entry["device"], entry["inode"]): entry["bytes"] for entry in allocation.values()}
    git_copies = sum(path.stat().st_size for path in sources)
    return diagnose.DISK_LIMIT - previous.usage()["charged_bytes"] - sum(unique.values()) - git_copies


class Space:
    """Charge new runs and runtime growth on top of the existing shared weekly limit."""

    def __init__(self, output):
        self.output = output
        self.lock = RLock()
        prior = new_fit_workers.FitBudget(new_fit_workers.OUTPUT).previous
        self.remaining = inherited_quota_room(prior)
        self.prior_runtime = diagnose.inventory(ROOT / ".runtime")

    def require(self, size):
        if size < 0:
            raise ValueError("Invalid disk reservation")
        with self.lock:
            entries = diagnose.inventory(self.output)
            charged = {(entry["device"], entry["inode"]): entry["bytes"] for entry in entries.values()}
            for path, entry in diagnose.inventory(ROOT / ".runtime").items():
                old = self.prior_runtime.get(path, {})
                key = entry["device"], entry["inode"]
                increase = entry["bytes"]
                if key == (old.get("device"), old.get("inode")):
                    increase = max(0, increase - old["bytes"])
                charged[key] = max(increase, charged.get(key, 0))
            room = self.remaining - sum(charged.values())
            block = max(4096, os.statvfs(self.output).f_frsize)
            reserved = ((size + block - 1) // block + 2) * block
            diagnose.require_space(self.output, reserved)
            if reserved > room:
                raise RuntimeError(f"Scenario comparison needs {reserved:,} bytes; {room:,} available under 3 GB")
            return room

    @contextmanager
    def writing(self, size=0):
        with self.lock:
            self.require(size)
            yield


def implementation():
    files = {*runtime_sources(ROOT), "cluster", "ledger.py", "model.py", "run.py", "requirements.txt",
             "scenario_compare.py", "history.py", "diagnose.py", "reference_model.py",
             "transfer_train.py", "experiments.json",
             "week_compare.py", "week_train.py", "extended_train.py", "transfer_run.py",
             "diagnostics/student_evidence.py", "diagnostics/inspect_week_comparison.py",
             "diagnostics/new_fit_workers.py"}
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "training").glob("*.py"))
    return ledger.code_record(ROOT, sorted(files))


def inputs():
    config = history.read(ROOT / "experiments.json")
    assets = {key: run.checked_asset(config["assets"][key]) for key in ("base", "registry", "tokenizer")}
    return assets, scenario_dev.load_panel(assets["registry"][0], DEV)


def preflight(panel):
    roots = scenario_train.load_roots()
    primary = [row for row in panel.plan if row["primary"]]
    if (len(roots) != UPDATES or len(primary) != 1024 or len({r["dialogue_id"] for r in primary}) != 1024
            or any(r["panel"] != "closed_loop" or r["cohort"] != "supported" for r in primary)
            or len([r for r in panel.plan if r["cohort"] == "outside_scope"]) != 128
            or len(panel.registry.tools) != 97):
        raise ValueError("Unexpected TRAIN/DEV shape or function registry")
    if {r["science_pair_sha256"] for r in roots} & {r["pair_key"] for r in primary}:
        raise ValueError("A fresh DEV scientific pair is present in TRAIN")
    return roots


def freeze_inputs(assets, panel, roots, clock):
    origin, control, old_identity, old_exposure = saved_sources(assets)
    path = OUTPUT / "experiment.json"
    code = implementation()
    if path.exists():
        prior = student_evidence.read(ROOT, path)
        if prior["code"]["files"] == code["files"]:
            code = prior["code"]
    manifest = {
        "protocol": NAME, "code": code, "runtime": run.four_gpu_identity(),
        "origin": origin, "weekly": control, "weekly_exposure": old_exposure,
        "weekly_result": file_info(RUNS / week.NAME / "result.json"), "recipe": old_identity["recipe"],
        "architecture_id": old_identity["architecture_id"], "architecture": old_identity["architecture"],
        "execution": old_identity["execution"], "assets": {key: pair[1] for key, pair in assets.items()},
        "dev": file_info(DEV), "train_roots": file_info(TRAIN), "replay": run.checked_asset(week.TRAIN)[1],
        "bundle_sha256": panel.bundleHash, "plan_sha256": history.digest(panel.plan), "roots": len(roots),
        "updates": UPDATES, "primary": "new minus weekly-full; one preselected answer and state per dialogue",
        "seed": week.SEED, "independence_of_authored_roots_verified": False,
        "primary_uncertainty_unit": "shared dialogue design family",
        "TEST_opened": False, "release_ready": False,
    }
    diagnose.immutable(path, manifest)
    budget = OUTPUT / "budget.json"
    binding = history.digest(manifest)
    if not budget.exists() and any((OUTPUT / p).exists() for p in ("rollouts", "jobs", "eval")):
        raise ValueError("A previous experiment stage exists without its time budget")
    start = student_evidence.read(ROOT, budget)["started"] if budget.exists() else clock
    if not isinstance(start, (int, float)) or not 0 < start <= clock:
        raise ValueError("Invalid experiment start time")
    diagnose.immutable(budget, {"started": start, "hours": HOURS, "manifest_sha256": binding})
    return manifest, start + HOURS * 3600


class Training(history.ClusterBackend):
    def __init__(self, directory, plans, manifest, assets, space):
        self.runner, self.schedules, self.assets = run, plans, assets
        self.receipt, self.hardware = manifest["origin"], manifest["runtime"]
        self.args = SimpleNamespace(run_id=NAME, runs=directory)
        self.budget = SimpleNamespace(account=None)
        self.identities, self.experiments = {}, {}
        for arm in ("pilot", "new"):
            plan = plans[arm]
            pilot = arm == "pilot"
            updates = week.PILOT_UPDATES if pilot else UPDATES
            kind = "pilot" if pilot else "comparison"
            experiment = {"kind": kind, "training": {"arm": arm, "updates": updates},
                          "milestones": [] if pilot else [updates]}
            self.experiments[arm] = experiment
            train = dict(assets["train"][1], arm=arm, rows=len(plan.rows), schedule_sha256=plan.sha256)
            self.identities[arm] = {
                **{key: manifest[key] for key in ("runtime", "code", "architecture", "architecture_id", "execution")},
                "initial_checkpoint": self.receipt["checkpoint"], "origin": self.receipt,
                "base": assets["base"][1], "tokenizer": assets["tokenizer"][1],
                "experiment_id": arm, "training_manifest": history.digest(manifest), "train": train,
                "evaluation": dict(manifest["dev"], split="DEV-HISTORY"),
                "recipe": dict(manifest["recipe"], kind=kind, training=experiment["training"],
                               milestones=experiment["milestones"], initial_step=START, examples_per_update=4,
                               checkpoint_interval=week.CHECKPOINT_INTERVAL, pilot={"id": "pilot", "updates": 2},
                               order="scenario curriculum, seed 1729"),
            }
            plan.space_check = lambda: space.require(2 * run.checkpoint_budget(assets) + 4 * week.MIB)
        self.identities["control-1729"] = self.identities["new"]

    def finish(self, deadline):
        pilot = self.pilot(deadline)
        job = self.job("new")
        path = self.args.runs / job.run_id / f"checkpoint-step-{END}.safetensors"
        if not path.exists():
            run.train(job, self.identities["new"], self.experiments["new"], self.assets,
                      self.schedules["new"], until=UPDATES, lease_held=True, deadline=deadline)
        self.validate_checkpoint(path, "new", END)
        return file_info(path), pilot


def replay_shard(panel, path, name, gpu, worker, generate, check):
    if path.is_symlink() or (path.exists() and (not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_nlink != 1)):
        raise ValueError(f"Unexpected DEV shard path {path}")
    plan = [r for r in panel.plan if shardOf(r, 4) == gpu]
    saved = diagnose.recover_jsonl(path)
    if len(saved) > len(plan):
        raise ValueError("Extra records in saved DEV shard")
    core = api()
    harness = scenario_dev.make_harness(core)
    sessions = {}
    with path.open("ab") as stream:
        for index, row in enumerate(plan):
            check()
            key = row.get("dialogue_id")
            before = sessions.get(key) or harness.initial(panel.registry, row)
            resolved = harness.resolve(row, before)
            prompt = renderPrompt(panel.registry, core, before, resolved["question"])
            previous = saved[index] if index < len(saved) else None
            generation = previous["generation"] if previous is not None else {
                **generate(prompt), "diagnostic_worker_sha256": worker}
            if (generation.get("diagnostic_worker_sha256") != worker
                    or generation.get("error") not in (None, "context_overflow")
                    or generation.get("input_sha256", digest(prompt)) != digest(prompt)):
                raise ValueError(f"Wrong provider, binding or input at {row['case_id']}")
            obs = full_observation(panel, harness, row, before, resolved, prompt, generation)
            compact = compactObservation(obs)
            if previous is None:
                diagnose.append_observation(stream, compact)
                if index == len(saved) or (index + 1) % 25 == 0:
                    print(f"[{name} GPU {gpu}] DEV {index + 1}/{len(plan)}", flush=True)
            elif compact != previous:
                raise ValueError(f"Saved DEV result does not replay at {row['case_id']}")
            if key:
                sessions[key] = obs["after"]


def evaluate(panel, assets, name, checkpoint, binding, deadline):
    directory = diagnose.directory((OUTPUT / "eval" / name).relative_to(ROOT))
    path = verified(checkpoint)
    records = {key: assets[key][1] for key in ("base", "tokenizer")}
    stop = Event()

    def shard(gpu):
        worker = history.digest([binding, name, checkpoint, gpu])
        provider = None
        with ExitStack() as stack:
            def check():
                if stop.is_set():
                    raise RuntimeError("Evaluation interrupted")
                run.check_deadline(deadline)

            def generate(prompt):
                nonlocal provider
                if provider is None:
                    runtime, provider = diagnose.student_provider(path, records, gpu)
                    stack.callback(runtime.close)
                    if runtime.step != MODELS[name] or runtime.tokenizer_sha256 != records["tokenizer"]["sha256"]:
                        raise ValueError("DEV checkpoint or tokenizer mismatch")
                return provider(prompt)

            replay_shard(panel, directory / f"gpu-{gpu}.jsonl", name, gpu, worker, generate, check)

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(shard, gpu) for gpu in range(4)]
        try:
            for future in as_completed(pending):
                future.result()
        finally:
            stop.set()
    return collect_scores(panel, directory, name, checkpoint, binding)


def collect_scores(panel, directory, name, checkpoint, binding):
    paths = [directory / f"gpu-{gpu}.jsonl" for gpu in range(4)]
    for path in paths:
        student_evidence.checked_path(ROOT, path)
    scores = diagnose.merged_rows(paths, [r["case_id"] for r in panel.plan])
    for row, saved in zip(panel.plan, scores, strict=True):
        expected = history.digest([binding, name, checkpoint, shardOf(row, 4)])
        if (saved["generation"]["diagnostic_worker_sha256"] != expected
                or saved["bundle_sha256"] != panel.bundleHash):
            raise ValueError(f"Unbound evaluation receipt at {row['case_id']}")
    failures = history.infrastructure_failures(scores)
    if failures:
        raise RuntimeError(f"DEV infrastructure failure at {failures[0]}")
    return scores, {"checkpoint": checkpoint, "scores": scenario_dev.summarize_panel(panel, scores),
                    "shards": [file_info(p) for p in paths]}


def paired(panel, rows, reference, candidate="new"):
    ids = {r["case_id"] for r in panel.plan if r["primary"]}
    left, right = [{r["case_id"]: r for r in rows[name] if r["case_id"] in ids}
                   for name in (reference, candidate)]
    if set(left) != ids or set(right) != ids or len(ids) != 1024:
        raise ValueError("Fresh DEV must cover all 1,024 primary cases in each arm")
    def good(row):
        return row["success"] is True and row["critical_status"] == "none_observed"

    gains = sum(good(right[i]) and not good(left[i]) for i in ids)
    losses = sum(good(left[i]) and not good(right[i]) for i in ids)
    by_design = {}
    new_critical = []
    bound_low = bound_high = 0
    for cid in sorted(ids):
        a, b = left[cid], right[cid]
        diff = int(good(b)) - int(good(a))
        group = by_design.setdefault(a["bootstrap_family_id"], {"n": 0, "gains": 0, "losses": 0})
        group["n"] += 1
        group["gains"] += int(diff > 0)
        group["losses"] += int(diff < 0)
        if b["critical_status"] == "detected" and a["critical_status"] != "detected":
            new_critical.append(cid)
        bound_low += diff - int(a["critical_status"] == "review_required")
        bound_high += diff + int(b["critical_status"] == "review_required")
    return {"n": len(ids), "gains": gains, "losses": losses, "delta": (gains-losses) / len(ids),
            "by_design_family": by_design, "new_primary_critical_flags": new_critical,
            "unresolved_primary_net_bounds": [bound_low, bound_high],
            "family_bootstrap_95": history.paired_bootstrap(left, right, seed=week.SEED)}


def comparisons(panel, rows):
    return {
        "new_minus_weekly_full": paired(panel, rows, "weekly-full"),
        "new_minus_parent": paired(panel, rows, "parent"),
        "weekly_full_minus_parent": paired(panel, rows, "parent", "weekly-full"),
    }


def completed_report(path, manifest, panel):
    result = student_evidence.read(ROOT, path)
    binding = history.digest(manifest)
    training = student_evidence.read(ROOT, verified(result["training"]))
    if (result["status"] != "complete" or result["manifest_sha256"] != binding
            or training["manifest_sha256"] != binding or set(result["models"]) != set(MODELS)):
        raise ValueError("Unexpected completed scenario result")
    verified(training["source"])
    verified(result["pilot"]["checkpoint"])
    rows = {}
    new_file = OUTPUT / "jobs" / (NAME + "-new") / f"checkpoint-step-{END}.safetensors"
    expected = {"parent": manifest["origin"]["checkpoint"], "weekly-full": manifest["weekly"],
                "new": file_info(new_file)}
    for name, checkpoint in expected.items():
        verified(checkpoint)
        saved = result["models"][name]
        if saved["checkpoint"] != checkpoint:
            raise ValueError(f"Unexpected completed checkpoint for {name}")
        rows[name], computed = collect_scores(panel, OUTPUT / "eval" / name, name, checkpoint, binding)
        if saved != computed:
            raise ValueError(f"Completed scores or shards changed for {name}")
    if comparisons(panel, rows) != result["paired"]:
        raise ValueError("Paired results no longer reproduce from the saved evidence")
    return result


def show(result):
    for name in MODELS:
        scores = result["models"][name]["scores"]
        metrics = ", ".join(f"{key} {scores[key]['passed']}/{scores[key]['planned']}"
                            for key in ("primary", "whole_dialogues", "outside_scope"))
        print(f"{name}: {metrics}, critical {scores['critical_detected']}, unresolved {scores['critical_review_required']}")
    diff = result["paired"]["new_minus_weekly_full"]
    ci = diff["family_bootstrap_95"]
    print(f"New minus weekly-full: {diff['gains']} gains, {diff['losses']} losses; {100*diff['delta']:+.1f} pp "
          f"(design-family bootstrap 95% [{100*ci['lower']:+.1f}, {100*ci['upper']:+.1f}]).")
    print(f"DEV has {diff['n']} authored roots in {len(diff['by_design_family'])} design families. "
          f"New primary critical flags: {len(diff['new_primary_critical_flags'])}.")
    print(f"Report: {OUTPUT / 'result.json'}", flush=True)


def execute():
    private_directory(ROOT, RUNS.relative_to(ROOT))
    with ledger.execution_lease(RUNS) as lease:
        start = time()
        private_directory(ROOT, OUTPUT.relative_to(ROOT))
        space = Space(OUTPUT)
        diagnose.ACTIVE_BUDGET = space
        try:
            assets, panel = inputs()
            roots = preflight(panel)
            manifest, deadline = freeze_inputs(assets, panel, roots, start)
            binding = history.digest(manifest)
            path = OUTPUT / "result.json"
            if path.exists():
                show(completed_report(path, manifest, panel))
                return
            run.check_deadline(deadline)
            checkpoint = verified(manifest["origin"]["checkpoint"])
            assets["initial_checkpoint"] = checkpoint, manifest["origin"]["checkpoint"]
            print("Collecting two actual parent replies per new TRAIN scenario on four GPUs", flush=True)
            observations = scenario_rollout.collect(OUTPUT, roots, checkpoint, assets, lease, binding, deadline, space)
            plans, exposure = scenario_train.prepare(OUTPUT, observations, reserve=space.require)
            assets["train"] = plans["new"].path, file_info(plans["new"].path)
            if len(plans["new"].rows) != UPDATES * 4 or len(plans["pilot"].rows) != 8:
                raise ValueError("Training schedule does not match the requested update count")
            diagnose.immutable(OUTPUT / "training.json", {"manifest_sha256": binding, "source": assets["train"][1],
                             "exposure": exposure, "schedules": {k: v.sha256 for k, v in plans.items()}})
            jobs = diagnose.directory((OUTPUT / "jobs").relative_to(ROOT))
            backend = Training(jobs, plans, manifest, assets, space)
            print("Training new arm from step 7991 to 12035 after four-GPU parity pilot", flush=True)
            new, pilot = backend.finish(deadline)
            checkpoints = {"new": new, "parent": manifest["origin"]["checkpoint"], "weekly-full": manifest["weekly"]}
            rows, models = {}, {}
            for name in MODELS:
                print(f"Fresh closed-loop DEV: {name}, step {MODELS[name]}, four GPUs", flush=True)
                rows[name], models[name] = evaluate(panel, assets, name, checkpoints[name], binding, deadline)
            token_change = {key: exposure[key] - manifest["weekly_exposure"][key]
                            for key in ("prompt_tokens", "target_tokens")}
            result = {"status": "complete", "manifest_sha256": binding, "pilot": pilot, "models": models,
                      "training": file_info(OUTPUT / "training.json"), "new_minus_weekly_tokens": token_change,
                      "paired": comparisons(panel, rows),
                      "independent_scientific_review": False, "release_ready": False}
            diagnose.immutable(path, result)
            show(result)
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gpus", type=int, choices=(4,))
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        assets, panel = inputs()
        roots = preflight(panel)
        print(f"TRAIN: {len(roots)} new roots; DEV: {len(panel.plan)} turns. Complete registry: 97 domain functions.",
              flush=True)
        print(history.canonical(scenario_train.audit()), flush=True)
        print(history.canonical(scenario_dev.check_panel(panel, assets["tokenizer"][0])), flush=True)
    else:
        execute()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f"Scenario comparison: {error}")
