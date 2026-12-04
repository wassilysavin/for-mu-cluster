"""Compare the pilot's frozen policies on a stratified sample of the open scenario DEV."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from time import time

import diagnose
import ledger
import run
from diagnostics import paired_teacher_cases, plan_panel_expanded
from diagnostics.plan_choice_budget_compat import check_legacy_protocol
from diagnostics.plan_choice_report import show, summarize
from diagnostics.plan_choice_uncertainty import family_contrasts, show_family_contrasts
from eval_tools.io import digest, require
from evaluation.schema import canonical
from private_runtime import ROOT, private_directory
from qualify_reference import writable_file


NAME = "native-plan-choice-expanded-v1"
OUTPUT = ROOT / "runs" / NAME
BLOCK = 16
SHUTDOWN_RESERVE = 60


class ComputeCutoff(Exception):
    """Leave time for in-flight workers to close before the hard GPU cutoff."""


def stop_before_next_turn(worker, compute_end):
    class TimedDecision(worker.Decision):
        def predict(self, arm, view):
            if time() >= compute_end - SHUTDOWN_RESERVE:
                raise ComputeCutoff
            return super().predict(arm, view)

    worker.Decision = TimedDecision


def load_worker():
    # Pilot receipts bind the bytes of plan_choice.py. Its evaluation and resume
    # functions resolve the panel and output directory from their module instance.
    # Keep the original module and its receipts usable in this same interpreter.
    spec = spec_from_file_location("_gemprf_expanded_plan_worker", ROOT / "plan_choice.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the frozen native plan comparison")
    worker = module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.NAME = NAME
    worker.OUTPUT = OUTPUT
    worker.plan_panel = plan_panel_expanded
    return worker


def experiment_identity(worker, panel_hash, source, assets):
    recipe = worker.experiment_identity(panel_hash, source, assets)
    additional = ("plan_choice_expanded.py", "diagnostics/plan_panel_expanded.py", "diagnostics/plan_choice_budget.py",
                  "diagnostics/plan_choice_uncertainty.py", "diagnostics/plan_choice_budget_compat.py")
    records = {record["path"]: record for record in recipe["files"]}
    for path in additional:
        records[path] = worker.scenario.file_info(ROOT / path)
    return {**recipe, "report_block_size": BLOCK, "files": [records[path] for path in sorted(records)]}


def verify_controls(worker, gpus, binding, original, source):
    for gpu in gpus:
        case = worker.original_control(gpu, original, source)
        path = writable_file(worker.OUTPUT / f"control-{gpu}.json")
        require(diagnose.read(path) == {"binding": binding, **worker.control_record(case)},
                f"Invalid saved greedy parity control on GPU {gpu}")


def aggregate(ids, panel_hash, results):
    report = summarize(results, ids, panel_hash)
    families = {ep: result["rows"][0]["bootstrap_family_id"]
                for ep, result in zip(ids, results["A"], strict=True)}
    report["family_contrasts"] = family_contrasts(report, families)
    return report


def make_report(worker, ids, panel_hash, binding, original, source):
    verify_controls(worker, range(4), binding, original, source)
    results = {arm: [worker.read_episode(arm, episode, binding) for episode in ids] for arm in worker.ARMS}
    return aggregate(ids, panel_hash, results)


def completed_prefix(ids, complete):
    first_gap = next((index for index, episode in enumerate(ids) if episode not in complete), len(ids))
    return ids[:first_gap // BLOCK * BLOCK]


def report_progress(worker, ids, panel_hash, binding, original, source):
    complete = {ep for ep in ids if all(worker.result_path(arm, ep).exists() for arm in worker.ARMS)}
    prefix = completed_prefix(ids, complete)
    if prefix:
        result = make_report(worker, prefix, panel_hash, binding, original, source)
    else:
        gpus = sorted({i % 4 for i, ep in enumerate(ids) if ep in complete})
        verify_controls(worker, gpus, binding, original, source)
    for ep in sorted(complete.difference(prefix)):
        for arm in worker.ARMS:
            worker.read_episode(arm, ep, binding)
    print(f"Verified A/B/C for {len(complete)}/{len(ids)} dialogues. "
          f"Predeclared balanced prefix: {len(prefix)}/{len(ids)} dialogues.", flush=True)
    if not prefix:
        return
    result["planned_dialogues"] = len(ids)
    result["evaluated_prefix"] = list(prefix)
    name = "result.json" if len(prefix) == len(ids) else f"result-prefix-{len(prefix)}.json"
    path = writable_file(worker.OUTPUT / name)
    diagnose.immutable(path, {"binding": binding, "result": result})
    show(result)
    show_family_contrasts(result["family_contrasts"])
    print(f"Report: {path}", flush=True)


def select_manifest(path, recipe, report_only):
    if not path.exists():
        require(not report_only, "Missing expanded experiment manifest")
        return diagnose.immutable(path, {"protocol": recipe, "hardware": run.four_gpu_identity()})
    manifest = diagnose.read(path)
    if not report_only:
        require(manifest["hardware"] == run.four_gpu_identity(), "Expanded comparison hardware changed")
    if manifest["protocol"] != recipe:
        controllers = check_legacy_protocol(ROOT, manifest["protocol"], recipe)
        change = {"original_manifest_sha256": digest(manifest), "controllers": controllers}
        receipt = writable_file(path.with_name("budget-controller-update.json"))
        if receipt.exists():
            require(diagnose.read(receipt) == change, "Budget controller receipt changed")
        elif not report_only:
            diagnose.immutable(receipt, change)
    return manifest


def execute(*, report_only=False):
    from diagnostics.plan_choice_budget import checked_budget, effective_budget

    worker = load_worker()
    ids = plan_panel_expanded.dialogue_ids()
    with ledger.execution_lease(ROOT / "runs"):
        path = writable_file(OUTPUT / "experiment.json")
        if report_only and not path.exists():
            require(not any(OUTPUT.glob("[ABC]-*.json")) and not any(OUTPUT.glob("result*.json")),
                    "Saved records exist without their expanded experiment manifest")
            print(f"Verified A/B/C for 0/{len(ids)} dialogues. Predeclared balanced prefix: 0/{len(ids)} dialogues.")
            return
        print("Verifying original scenario evidence and new checkpoint.", flush=True)
        original, source = paired_teacher_cases.load_source()
        assets, checkpoint = worker.verified_inputs(source)
        panel_hash = plan_panel_expanded.check_panel()["panel_sha256"]
        recipe = experiment_identity(worker, panel_hash, source, assets)
        budget_path = OUTPUT / "time-budget.json"
        recipe["time_budget"] = checked_budget(budget_path)
        private_directory(ROOT, OUTPUT.relative_to(ROOT))
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT, create=not report_only)
        try:
            manifest = select_manifest(path, recipe, report_only)
            binding = digest(manifest)
            if not report_only:
                stop_before_next_turn(worker, effective_budget(budget_path)["compute_end"])
                worker.run_shards(ids, binding, checkpoint, assets, original, source)
            report_progress(worker, ids, panel_hash, binding, original, source)
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the selected DEV dialogues and oracle on CPU")
    mode.add_argument("--report", action="store_true", help="verify progress and report the balanced prefix on CPU")
    mode.add_argument("--compute-to-deadline", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--hours", type=float, default=5, help="total hours including the pilot (default 5, maximum 9)")
    parser.add_argument("--gpus", type=int, choices=[4], default=4)
    args = parser.parse_args()
    if args.check:
        print(canonical(plan_panel_expanded.check_panel()))
    elif args.report:
        execute(report_only=True)
    elif args.compute_to_deadline:
        from diagnostics.plan_choice_budget import arm_compute_timer
        arm_compute_timer()
        try:
            execute()
        except ComputeCutoff:
            print("Stopping at a turn boundary before the GPU deadline.", flush=True)
            raise SystemExit(124) from None
    else:
        from diagnostics.plan_choice_budget import run_with_budget
        run_with_budget(args.hours)


if __name__ == "__main__":
    main()
