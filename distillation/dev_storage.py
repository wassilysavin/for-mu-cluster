"""Persist losslessly compressed DEV receipts while replaying the original evaluator."""

from pathlib import Path
from contextlib import nullcontext
import json

import diagnose
from diagnostics import student_evidence
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, shardOf
from eval_tools.io import digest, require
from evaluation import api
from evaluation.history_train import renderPrompt
import history
from ledger import file_record
from private_runtime import ROOT
from training import scenario_dev
from training.scenario_train import staging_file
from . import records, scoring


CHUNK_CASES = 64
CHUNK_BYTES = 1024**2


def _writable(path):
    path = Path(path)
    require(history.contained(path, ROOT) == path and not path.is_symlink()
            and (not path.exists() or path.is_file() and path.stat().st_nlink == 1),
            f"Compressed DEV path must be a private regular file: {path}")
    return path


def _read(path, *, immutable=False):
    path = _writable(path)
    output = []
    if immutable:
        raw = path.read_bytes()
        require(not raw or raw.endswith(b"\n"), "Published DEV shard has an incomplete tail")
        envelopes = [json.loads(line) for line in raw.splitlines()]
    else:
        envelopes = diagnose.recover_jsonl(path)
    for envelope in envelopes:
        value = records.unpack(envelope)
        if "case_id" in value:
            output.append(value)
            continue
        require(set(value) == {"root_id", "observations"}
                and isinstance(value["observations"], list)
                and 0 < len(value["observations"]) <= CHUNK_CASES,
                "Invalid compressed DEV chunk structure")
        rows = value["observations"]
        require(all(type(row) is dict and type(row.get("case_id")) is str and row["case_id"]
                    and "root_id" not in row for row in rows), "Invalid DEV chunk observation")
        ids = [row["case_id"] for row in rows]
        require(len(ids) == len(set(ids)) and value["root_id"] == "dev-chunk-" + digest(ids),
                "DEV chunk identity differs from its ordered cases")
        require(len(rows) == 1 or len(diagnose.canonical(value).encode()) <= CHUNK_BYTES,
                "Compressed DEV chunk exceeds its decoded limit")
        output.extend(rows)
    return output


def _publication(directory):
    path = _writable(directory / "result.json")
    if not path.exists():
        return None
    value = json.loads(path.read_bytes())
    require(type(value) is dict and type(value.get("checkpoint")) is dict
            and type(value.get("scores")) is dict and type(value.get("shards")) is list
            and len(value["shards"]) == 4, "Invalid published DEV result")
    expected = [(directory / f"gpu-{gpu}.jsonl").relative_to(ROOT).as_posix() for gpu in range(4)]
    require(all(type(entry) is dict and set(entry) == {"path", "bytes", "sha256"}
                for entry in value["shards"])
            and [entry["path"] for entry in value["shards"]] == expected,
            "Published DEV shard paths changed")
    return value


def _verify_published_shard(published, path, gpu):
    require(path.is_file(), f"Missing published DEV shard: {path.name}")
    student_evidence.verify(ROOT, path, published["shards"][gpu])


def _chunks(rows):
    pending, size = [], 256
    for row in rows:
        length = len(diagnose.canonical(row).encode()) + 1
        if pending and (len(pending) == CHUNK_CASES or size + length > CHUNK_BYTES):
            yield pending
            pending, size = [], 256
        if length + 256 > CHUNK_BYTES:
            yield [row]
        else:
            pending.append(row)
            size += length
    if pending:
        yield pending


def compact_shards(directory):
    """Atomically compact new completed shards; published evidence stays immutable."""
    paths = [_writable(directory / f"gpu-{gpu}.jsonl") for gpu in range(4)]
    require(all(path.is_file() for path in paths), "All four DEV shards are required before compaction")
    before_bytes = after_bytes = changed = 0
    for path in paths:
        original = path.read_bytes()
        rows = _read(path, immutable=(directory / "result.json").exists())
        require(len({row["case_id"] for row in rows}) == len(rows), "Duplicate DEV case before compaction")
        candidate = bytearray()
        for chunk in _chunks(rows):
            value = {"root_id": "dev-chunk-" + digest([row["case_id"] for row in chunk]), "observations": chunk}
            if len(diagnose.canonical(value).encode()) > records.MAX_RECORD_BYTES:
                require(len(chunk) == 1, "DEV chunk exceeds the journal record limit")
                value = chunk[0]
            candidate.extend((diagnose.canonical(records.envelope(value)) + "\n").encode())
        before_bytes += len(original)
        if bytes(candidate) != original and len(candidate) < len(original):
            require(not (directory / "result.json").exists(), "Published DEV shards cannot be compacted")
            with diagnose.guarded_write(path, len(candidate) + 65536), staging_file(path) as stream:
                stream.write(candidate)
            changed += 1
            after_bytes += len(candidate)
        else:
            after_bytes += len(original)
    return {"shards": 4, "compacted_shards": changed, "before_bytes": before_bytes, "after_bytes": after_bytes}


def replay_shard(panel, path, name, gpu, worker, generate, check):
    """Resume exact case boundaries; every cached answer and state is graded again."""
    path = _writable(path)
    require(type(gpu) is int and 0 <= gpu < 4, "Invalid DEV shard")
    published = _publication(path.parent)
    if published is not None:
        _verify_published_shard(published, path, gpu)
    plan = [row for row in panel.plan if shardOf(row, 4) == gpu]
    saved = _read(path, immutable=published is not None)
    require(len(saved) <= len(plan), "Extra compressed DEV receipts")
    require(published is None or len(saved) == len(plan), "Published DEV shard lacks complete planned evidence")
    core, harness = api(), scenario_dev.make_harness(api())
    sessions = {}
    with nullcontext(None) if published is not None else path.open("ab") as stream:
        for index, row in enumerate(plan):
            check()
            key = row.get("dialogue_id")
            before = sessions.get(key) or harness.initial(panel.registry, row)
            resolved = harness.resolve(row, before)
            prompt = renderPrompt(panel.registry, core, before, resolved["question"])
            previous = saved[index] if index < len(saved) else None
            require(published is None or previous is not None, "Published DEV cannot generate a missing answer")
            generation = previous["generation"] if previous is not None else {
                **generate(prompt), "diagnostic_worker_sha256": worker}
            require(generation.get("diagnostic_worker_sha256") == worker
                    and generation.get("error") in (None, "context_overflow")
                    and generation.get("input_sha256", digest(prompt)) == digest(prompt),
                    f"Unbound compressed DEV generation: {row['case_id']}")
            observation = full_observation(panel, harness, row, before, resolved, prompt, generation)
            compact = compactObservation(observation)
            if previous is None:
                diagnose.append_observation(stream, records.envelope(compact))
                if index == len(saved) or (index + 1) % 25 == 0:
                    print(f"[{name} GPU {gpu}] DEV {index + 1}/{len(plan)}", flush=True)
            else:
                require(previous == compact, f"Compressed DEV answer, state or score does not replay: {row['case_id']}")
            if key:
                sessions[key] = observation["after"]


def collect_scores(panel, directory, name, checkpoint, binding):
    """Require every planned receipt on its frozen shard before computing any result."""
    paths = [directory / f"gpu-{gpu}.jsonl" for gpu in range(4)]
    published = _publication(directory)
    require(published is None or published["checkpoint"] == checkpoint, "Published DEV checkpoint changed")
    planned_ids = [row["case_id"] for row in panel.plan]
    require(len(planned_ids) == len(set(planned_ids)), "Duplicate planned DEV identity")
    by_id = {}
    for gpu, path in enumerate(paths):
        require(path.is_file(), f"Missing compressed DEV shard: {path.name}")
        if published is not None:
            _verify_published_shard(published, _writable(path), gpu)
        saved = _read(path, immutable=published is not None)
        expected = [row for row in panel.plan if shardOf(row, 4) == gpu]
        require([row["case_id"] for row in saved] == [row["case_id"] for row in expected],
                f"Missing, duplicate, reordered or unplanned compressed DEV receipt: {path.name}")
        worker = digest([binding, name, checkpoint, gpu])
        for row in saved:
            require(row["generation"].get("diagnostic_worker_sha256") == worker
                    and row.get("bundle_sha256") == panel.bundleHash,
                    f"Unbound compressed DEV receipt: {row['case_id']}")
            require(row["case_id"] not in by_id, "Duplicate compressed DEV identity")
            by_id[row["case_id"]] = row
    require(set(by_id) == set(planned_ids), "Incomplete compressed DEV evaluation")
    rows = [by_id[key] for key in planned_ids]
    failures = history.infrastructure_failures(rows)
    require(not failures, f"DEV infrastructure failure: {failures[:1]}")
    receipts = [file_record(student_evidence.checked_path(ROOT, path), relative_to=ROOT) for path in paths]
    result = {"checkpoint": checkpoint, "scores": scoring.summarize(panel, rows), "shards": receipts}
    require(published is None or result == published, "Published DEV summary does not reproduce")
    return rows, result
