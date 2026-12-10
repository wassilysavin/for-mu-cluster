"""Resume the frozen distillation study with a coordinator-owned teacher process."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from threading import current_thread, main_thread


REPAIR = "teacher-main-thread-v1"


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def contained(study, name):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe recovery receipt path")
    path = study.ROOT / relative
    require(path.resolve() == path and path.is_relative_to(study.ROOT), "Recovery path leaves the checkout")
    return path


def file_record(study, path):
    path = Path(path)
    relative = path.relative_to(study.ROOT).as_posix()
    contained(study, relative)
    with path.open("rb") as stream:
        checksum = sha256()
        size = 0
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
            size += len(block)
    return {"path": relative, "bytes": size, "sha256": checksum.hexdigest()}


def verify_record(study, receipt, *, prefix=False):
    path = contained(study, receipt["path"])
    require(type(receipt["bytes"]) is int and receipt["bytes"] >= 0, "Invalid recovery receipt size")
    if not prefix:
        require(file_record(study, path) == receipt, "Retained recovery artifact changed")
        return
    require(path.stat().st_size >= receipt["bytes"], "Retained journal prefix was truncated")
    checksum, remaining = sha256(), receipt["bytes"]
    with path.open("rb") as stream:
        while remaining:
            block = stream.read(min(remaining, 1024**2))
            require(block, "Retained journal prefix is incomplete")
            checksum.update(block)
            remaining -= len(block)
    require(checksum.hexdigest() == receipt["sha256"], "Retained journal prefix changed")


def retained_artifacts(study, manifest):
    retained = []
    baseline = study.OUTPUT / "eval" / "baseline"
    published = baseline / "result.json"
    if published.exists():
        value = study.diagnose.read(published)
        require(value["checkpoint"] == manifest["source"]["checkpoint"], "Retained baseline checkpoint differs")
        expected = {(baseline / f"gpu-{gpu}.jsonl").relative_to(study.ROOT).as_posix() for gpu in range(4)}
        require({row["path"] for row in value["shards"]} == expected, "Retained baseline shard set differs")
        for row in value["shards"]:
            verify_record(study, row)
            retained.append({"mode": "full", "file": row})
        retained.append({"mode": "full", "file": file_record(study, published)})
    warmup = study.OUTPUT / "teacher-warmup.json"
    if warmup.exists():
        retained.append({"mode": "full", "file": file_record(study, warmup)})
    for gpu in range(4):
        path = study.OUTPUT / "ordinary" / f"gpu-{gpu}.jsonl"
        if path.exists():
            list(study.journal_rows(path))
            retained.append({"mode": "prefix", "file": file_record(study, path)})
    return retained


def register(study, manifest, original_save):
    require(manifest["protocol"] == study.NAME, "Unexpected frozen experiment")
    for receipt in manifest["code"]["files"]:
        verify_record(study, receipt)
    path = study.OUTPUT / "infrastructure" / (REPAIR + ".json")
    fixed = {"schema": 1, "repair": REPAIR, "manifest_sha256": digest(manifest),
             "original_code_sha256": digest(manifest["code"]),
             "repair_source": file_record(study, Path(__file__).resolve()),
             "teacher_fingerprint": manifest["teacher"]["fingerprint"],
             "scope": "create teacher from the persistent main thread before inference workers",
             "model_math_or_recipe_changed": False,
             "cached_model_generations_repeated": False}
    if path.exists():
        value = study.diagnose.read(path)
        require(all(value.get(key) == item for key, item in fixed.items()), "Frozen infrastructure recovery changed")
    else:
        study.directory(path.parent)
        value = {**fixed, "retained": retained_artifacts(study, manifest)}
        original_save(path, value)
    for item in value["retained"]:
        require(item["mode"] in ("prefix", "full"), "Unknown retained-artifact policy")
        verify_record(study, item["file"], prefix=item["mode"] == "prefix")
    return file_record(study, path)


def needs_generation(study, inputs, manifest, phase, checkpoint, limit):
    path = study.directory(study.OUTPUT / phase)
    binding = study.phase_binding(manifest, phase, checkpoint)
    missing = False
    for gpu in range(4):
        planned = [root for root in inputs.roots if study.shard(root) == gpu]
        saved = list(study.journal_rows(path / f"gpu-{gpu}.jsonl"))
        require(len(saved) <= len(planned), "Too many retained rollout roots")
        for expected, observed in zip(planned, saved):
            require(observed["root_id"] == expected["root_id"] and observed["binding"] == binding,
                    "Retained rollout belongs to another root or phase")
        count = len(planned) if limit is None else min(limit, len(planned))
        missing |= len(saved) < count
    return missing


@contextmanager
def installed(study):
    """Apply one recorded infrastructure amendment without rewriting frozen source files."""
    original = {name: getattr(study, name) for name in ("freeze", "collect_phase", "save")}
    amendment = None

    def freeze(*args, **kwargs):
        nonlocal amendment
        manifest = original["freeze"](*args, **kwargs)
        amendment = register(study, manifest, original["save"])
        completed = study.OUTPUT / "result.json"
        if completed.exists():
            value = study.diagnose.read(completed)
            require(value.get("infrastructure_recovery") == amendment and amendment in value.get("evidence", []),
                    "Completed result lost its infrastructure recovery binding")
        return manifest

    def collect(inputs, manifest, phase, checkpoint, **options):
        owner = getattr(options.get("generate"), "__self__", None)
        if isinstance(owner, study.Teacher):
            require(current_thread() is main_thread(), "Teacher launch must belong to the coordinator main thread")
            require(amendment is not None, "Teacher recovery must be registered before inference")
            if needs_generation(study, inputs, manifest, phase, checkpoint, options.get("limit")):
                owner.start()
        return original["collect_phase"](inputs, manifest, phase, checkpoint, **options)

    def save(path, value):
        if Path(path) == study.OUTPUT / "result.json":
            require(amendment is not None, "Missing infrastructure recovery receipt")
            value = {**value, "infrastructure_recovery": amendment}
            require(amendment in value["evidence"], "Final evidence does not include infrastructure recovery")
        return original["save"](path, value)

    study.freeze, study.collect_phase, study.save = freeze, collect, save
    try:
        yield
    finally:
        for name, function in original.items():
            setattr(study, name, function)


def execute(study, *, report_only=False, check=False):
    amendment = study.OUTPUT / "infrastructure" / (REPAIR + ".json")
    if check or ((study.OUTPUT / "result.json").exists() and not amendment.exists()):
        return study.execute(report_only=report_only, check=check)
    with installed(study):
        return study.execute(report_only=report_only, check=check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=[4], default=4)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    import distill_compare as study
    print("Teacher lifetime recovery: baseline and saved generations are replayed on CPU; new server starts from the main thread.", flush=True)
    execute(study, report_only=args.report, check=args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}")
