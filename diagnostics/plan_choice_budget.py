"""Time the expanded comparison and recover its balanced report at the GPU cutoff."""

import math
import signal
import subprocess
import sys
import time

import diagnose
import ledger
from eval_tools.io import digest, require
from private_runtime import ROOT, private_directory
from qualify_reference import writable_file


MAX_HOURS = 9
EXTENSION = "time-budget-extension.json"
PILOT_STARTUP_ALLOWANCE = 300
REPORT_ALLOWANCE = 240


def pilot_charge(directory, now):
    """The pilot records files after its preflight. Count recorded elapsed time plus setup."""
    manifest = writable_file(directory / "experiment.json")
    if not manifest.exists():
        return 0
    result = writable_file(directory / "result.json")
    first = manifest.stat().st_mtime
    last = result.stat().st_mtime if result.exists() else max(first, now)
    require(first <= last, "Invalid pilot timestamps")
    return math.ceil(last - first) + PILOT_STARTUP_ALLOWANCE


def budget_record(hours, start, pilot_seconds):
    require(type(hours) in (float, int) and math.isfinite(hours) and 0 < hours <= MAX_HOURS,
            f"Set --hours between 0 (exclusive) and {MAX_HOURS}")
    end = start + max(0, math.floor(hours * 3600) - pilot_seconds)
    return {"hours": hours, "started": start, "pilot_seconds_charged": pilot_seconds, "end": end,
            "compute_end": max(start, end - REPORT_ALLOWANCE)}


def checked_budget(path, hours=None):
    record = diagnose.read(writable_file(path))
    require(type(record["pilot_seconds_charged"]) is int and record["pilot_seconds_charged"] >= 0
            and type(record["started"]) is int and record["started"] > 0
            and record == budget_record(record["hours"], record["started"], record["pilot_seconds_charged"]),
            "Invalid saved comparison budget")
    require(hours is None or hours == record["hours"], "Resume with the original --hours budget")
    return record


def extension_receipt(original):
    return {"original_sha256": digest(original), "budget": budget_record(
        MAX_HOURS, original["started"], original["pilot_seconds_charged"])}


def effective_budget(path):
    original = checked_budget(path)
    extension = writable_file(path.with_name(EXTENSION))
    if not extension.exists():
        return original
    expected = extension_receipt(original)
    require(original["hours"] < MAX_HOURS and diagnose.read(extension) == expected,
            "Invalid saved comparison budget extension")
    return expected["budget"]


def arm_compute_timer():
    # Default POSIX SIGALRM also terminates CUDA worker threads if the supervisor exits.
    from plan_choice_expanded import OUTPUT

    record = effective_budget(OUTPUT / "time-budget.json")
    remaining = record["compute_end"] - time.time()
    if remaining <= 0:
        raise SystemExit(124)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)


def run_until(entrypoint, flag, end):
    remaining = end - time.time()
    if remaining <= 0:
        return 124
    try:
        process = subprocess.run([sys.executable, "-Bu", str(entrypoint), flag], timeout=remaining)
    except subprocess.TimeoutExpired:
        return 124
    return 124 if process.returncode == -signal.SIGALRM else process.returncode


def run_with_budget(hours):
    from plan_choice import OUTPUT as pilot
    from plan_choice_expanded import OUTPUT, completed_prefix, plan_panel_expanded

    # The common lease prevents starting the timer while the earlier pilot is using the GPUs.
    with ledger.execution_lease(ROOT / "runs"):
        private_directory(ROOT, OUTPUT.relative_to(ROOT))
        path = writable_file(OUTPUT / "time-budget.json")
        if not path.exists():
            require(not writable_file(path.with_name(EXTENSION)).exists(), "Missing original comparison budget")
            now = time.time()
            record = budget_record(hours, math.floor(now), pilot_charge(pilot, now))
            ledger.publish_json(path, record)
        record = effective_budget(path)
        if hours != record["hours"]:
            require(hours == MAX_HOURS and record["hours"] < hours,
                    f"Resume with the saved budget of {record['hours']:g} hours. "
                    f"The supported extension sets a total of {MAX_HOURS} hours.")
            extension = extension_receipt(record)
            ledger.publish_json(writable_file(path.with_name(EXTENSION)), extension)
            record = extension["budget"]
    entrypoint = ROOT / "plan_choice_expanded.py"
    print(f"Budget {hours:g} h. Pilot and setup charged {record['pilot_seconds_charged'] / 60:.1f} min. "
          f"GPU time remaining {max(0, record['compute_end'] - time.time()) / 60:.1f} min.", flush=True)
    if time.time() < record["compute_end"]:
        status = run_until(entrypoint, "--compute-to-deadline", record["compute_end"])
        if status != 124:
            if status:
                raise SystemExit(status)
            return
    ids = plan_panel_expanded.dialogue_ids()
    files = {path.name for path in OUTPUT.iterdir()}
    saved = {ep for ep in ids if all(f"{arm}-{ep}.json" in files for arm in ("A", "B", "C"))}
    print(f"GPU time is up. All three receipts exist for {len(saved)}/{len(ids)} dialogues. "
          f"Balanced prefix awaiting CPU verification: {len(completed_prefix(ids, saved))}.", flush=True)
    status = run_until(entrypoint, "--report", record["end"])
    if status == 124:
        print("Time limit reached. Saved dialogues can be verified with --report on CPU.", flush=True)
    elif status:
        raise SystemExit(status)
