"""Read the latest saved progress or the verified result of the three-checkpoint comparison."""

import json
import subprocess
import sys

import scenario_compare as sc


def records(directory, path):
    try:
        sc.student_evidence.checked_path(directory, path)
        stream = path.open("rb")
    except FileNotFoundError:
        return
    with stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield line


def progress(directory):
    if not directory.exists():
        yield "No saved scenario run in this checkout."
        return
    directory = directory.resolve(strict=True)
    yield "No final report yet. Latest saved progress:"

    evaluation = directory / "eval"
    if evaluation.is_dir():
        for name in sc.MODELS:
            total = sum(1 for gpu in range(4) for _ in records(directory, evaluation / name / f"gpu-{gpu}.jsonl"))
            yield f"DEV {name}: {total}/3712 saved turns"
        return

    for arm, updates in (("new", sc.UPDATES), ("pilot", sc.week.PILOT_UPDATES)):
        journal = directory / "jobs" / f"{sc.NAME}-{arm}" / "events.jsonl"
        last, step = None, None
        for line in records(directory, journal):
            last = json.loads(line)
            if last["event"] in ("update", "checkpoint_loaded"):
                step = last["details"]["step"]
        if last is not None:
            if step is not None:
                yield f"Training {arm}: step {step} (+{step - sc.START}/{updates})"
            yield f"Last {arm} event: {last['event']} at {last['time']}"
            if last["event"] == "failed":
                yield str(last["details"]["message"])
            return

    if (directory / "training.json").is_file():
        yield "The TRAIN schedule is saved."
        return
    replies = sum(len(json.loads(line)["rows"]) for gpu in range(4)
                  for line in records(directory, directory / "rollouts" / f"gpu-{gpu}.jsonl"))
    yield f"TRAIN rollout: {replies}/{2 * sc.UPDATES} saved replies"
    if replies == 2 * sc.UPDATES:
        yield "All parent replies are saved. The next stage prepares the TRAIN schedule."


def pane_note():
    socket = sc.ROOT / ".runtime" / "tmux"
    if not socket.is_socket():
        return None
    try:
        capture = subprocess.run(
            ["tmux", "-S", str(socket), "capture-pane", "-p", "-J", "-t", "=scenario:"],
            capture_output=True, text=True, errors="replace", timeout=3,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    markers = ("Scenario comparison:", "TRAIN materialization:", "Training new arm from",
               "Collecting two actual parent replies", "Fresh closed-loop DEV:", "[TRAIN histories ",
               "[scenario-curriculum-v1-", "[parent GPU ", "[weekly-full GPU ", "[new GPU ")
    if capture.returncode == 0:
        return next((line for line in reversed(capture.stdout.splitlines()) if line.startswith(markers)), None)
    return None


def main():
    if sc.OUTPUT.exists():
        sc.student_evidence.checked_path(sc.ROOT, sc.OUTPUT)
    result = sc.OUTPUT / "result.json"
    if result.is_file():
        manifest = sc.student_evidence.read(sc.ROOT, sc.OUTPUT / "experiment.json")
        report = sc.completed_report(result, manifest, sc.scenario_dev.load_panel())
        print("COMPLETE")
        sc.show(report)
        return
    for line in progress(sc.OUTPUT):
        print(line)
    note = pane_note()
    if note:
        print(f"Last runner message in tmux: {note}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        sys.exit(f"Could not read scenario status: {error}")
