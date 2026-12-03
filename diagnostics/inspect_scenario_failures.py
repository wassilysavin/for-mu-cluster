"""Replay the three saved scenario runs on CPU and inspect the first nonpassing turns."""

import argparse
import sys

import scenario_compare as sc
from . import scenario_coverage, scenario_failures
from .paired_teacher_cases import replay_cases
from .student_evidence import read, verify


def replay_shard(panel, planned, path, worker, coverage, *, receipt=None):
    for case in replay_cases(panel, planned, path, worker, receipt=receipt):
        dialogue = case.row.get("dialogue_id")
        missing = coverage[dialogue]["missing_functions"] if dialogue else ()
        yield scenario_failures.turn_record(case.row, case.student, missing)


def check_totals(report, result):
    for model, arm in report["models"].items():
        scores = result["models"][model]["scores"]
        counts = {"primary": (arm["primary_pass"], arm["roots"]),
                  "whole_dialogues": (arm["whole_pass"], arm["roots"]),
                  "outside_scope": (arm["outside"]["pass"], arm["outside"].total())}
        if any(pair != (scores[k]["passed"], scores[k]["planned"]) for k, pair in counts.items()):
            raise ValueError(f"{model}: diagnostic pass counts differ from the original report")
        status = arm["all_turn_critical_status"]
        if (status["detected"], status["review_required"]) != (scores["critical_detected"], scores["critical_review_required"]):
            raise ValueError(f"{model}: diagnostic flag counts differ from the original report")
    paired = result["paired"]["new_minus_weekly_full"]
    flags = sorted(f["case_id"] for f in report["new_primary_flags"])
    changes = report["overall"]["paired"]["new minus weekly-full"]["primary"]
    if flags != sorted(paired["new_primary_critical_flags"]) or any(changes[k] != paired[k] for k in ("gains", "losses")):
        raise ValueError("Diagnostic paired primary results differ from the original report")


def inspect(progress=None):
    directory = sc.OUTPUT
    result_path = directory / "result.json"
    if not result_path.is_file():
        raise ValueError(f"Completed scenario report not found: {result_path}")
    manifest = read(sc.ROOT, directory / "experiment.json")
    panel = sc.scenario_dev.load_panel()
    if (manifest["protocol"] != sc.NAME or manifest["bundle_sha256"] != panel.bundleHash
            or manifest["plan_sha256"] != sc.history.digest(panel.plan)):
        raise ValueError("The saved scenario protocol, DEV inputs or turn order differ")
    verify(sc.ROOT, sc.TRAIN, manifest["train_roots"])
    verify(sc.ROOT, sc.DEV, manifest["dev"])
    if progress:
        progress("Проверяю итоговый отчёт, контрольные суммы и сохранённые оценки трёх чекпойнтов…")
    result = sc.completed_report(result_path, manifest, panel)
    coverage = scenario_coverage.describe(panel)
    shards = [[row for row in panel.plan if sc.shardOf(row, 4) == gpu] for gpu in range(4)]
    order = {row["case_id"]: i for i, row in enumerate(panel.plan)}
    arms = {}
    for model in sc.MODELS:
        saved = result["models"][model]
        turns = []
        for gpu, (planned, entry) in enumerate(zip(shards, saved["shards"], strict=True)):
            path = sc.student_evidence.checked_path(sc.ROOT, directory / "eval" / model / f"gpu-{gpu}.jsonl")
            if path.relative_to(sc.ROOT).as_posix() != entry["path"]:
                raise ValueError(f"{model}: unexpected saved shard path")
            if progress:
                progress(f"{model}: CPU, часть {gpu + 1}/4")
            worker = sc.history.digest([result["manifest_sha256"], model, saved["checkpoint"], gpu])
            turns.extend(replay_shard(panel, planned, path, worker, coverage, receipt=entry))
        turns.sort(key=lambda t: order[t["case_id"]])
        arms[model] = turns
    report = scenario_failures.summarize(arms, coverage)
    check_totals(report, result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", action="store_true", help="Also show the 16 authored design families")
    args = parser.parse_args()
    report = inspect(progress=lambda line: print(line, file=sys.stderr, flush=True))
    scenario_failures.print_summary(report, families=args.families)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        sys.exit(f"Could not inspect saved scenario results: {error}")
