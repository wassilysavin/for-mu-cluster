"""Rebuild paired teacher inputs from the completed student's actual DEV histories."""

from dataclasses import dataclass
from hashlib import sha256
import json

import scenario_compare as sc
from evaluation.schema import canonical
from . import student_evidence


@dataclass(frozen=True)
class PairedCase:
    row: dict
    before: dict
    resolved: dict
    prompt: str
    student: dict


def load_source():
    """Verify the completed scenario comparison on CPU and bind its new checkpoint and four shards."""
    manifest = student_evidence.read(sc.ROOT, sc.OUTPUT / "experiment.json")
    panel = sc.scenario_dev.load_panel()
    if (manifest["protocol"] != sc.NAME or manifest["bundle_sha256"] != panel.bundleHash
            or manifest["plan_sha256"] != sc.history.digest(panel.plan)):
        raise ValueError("The completed scenario run has a different DEV or turn order")
    student_evidence.verify(sc.ROOT, sc.TRAIN, manifest["train_roots"])
    student_evidence.verify(sc.ROOT, sc.DEV, manifest["dev"])
    student_evidence.verify(sc.ROOT, sc.scenario_dev.REGISTRY, manifest["assets"]["registry"])
    report_path = sc.OUTPUT / "result.json"
    receipt = sc.file_info(report_path)
    result = sc.completed_report(report_path, manifest, panel)
    student_evidence.verify(sc.ROOT, report_path, receipt)
    student = result["models"]["new"]
    return panel, {
        "result": receipt,
        "manifest_sha256": result["manifest_sha256"],
        "bundle_sha256": panel.bundleHash,
        "checkpoint": student["checkpoint"],
        "shards": student["shards"],
        "scores": student["scores"],
    }


def replay_cases(panel, planned, path, worker, *, receipt=None):
    """Replay the student's recorded generations; the teacher never advances this trajectory."""
    core = sc.api()
    harness = sc.scenario_dev.make_harness(core)
    sessions = {}
    checksum = sha256()
    with path.open("rb") as stream:
        for row in planned:
            case = row["case_id"]
            line = stream.readline()
            if not line.endswith(b"\n"):
                raise ValueError(f"{path.name}: incomplete record for {case}")
            checksum.update(line)
            saved = json.loads(line)
            gen = saved["generation"]
            if saved["case_id"] != case or gen["diagnostic_worker_sha256"] != worker:
                raise ValueError(f"{path.name}: unexpected case or worker at {case}")
            error = gen.get("error")
            if error not in (None, "context_overflow"):
                raise ValueError(f"{case}: infrastructure failure {error}")
            dialogue = row.get("dialogue_id")
            before = sessions.get(dialogue)
            if before is None:
                before = harness.initial(panel.registry, row)
            resolved = harness.resolve(row, before)
            prompt = sc.renderPrompt(panel.registry, core, before, resolved["question"])
            full = sc.full_observation(panel, harness, row, before, resolved, prompt, gen)
            if (error is None or "input_sha256" in gen) and gen.get("input_sha256") != full["prompt_sha256"]:
                raise ValueError(f"{case}: saved model input differs from replay")
            if canonical(sc.compactObservation(full)) != canonical(saved):
                raise ValueError(f"{case}: saved answer, state or score differs from replay")
            if dialogue:
                sessions[dialogue] = full["after"]
            yield PairedCase(row, before, resolved, prompt, full)
        if stream.read(1):
            raise ValueError(f"{path.name}: extra records after the planned shard")
        if receipt is not None and (stream.tell() != receipt["bytes"] or checksum.hexdigest() != receipt["sha256"]):
            raise ValueError(f"{path.name}: replayed shard differs from its completed receipt")


def iter_shard(panel, source, gpu):
    """Yield every frozen before-state, original prompt and replay-verified student score for one GPU."""
    if type(gpu) is not int or gpu not in range(4):
        raise ValueError("Expected a scenario GPU shard between 0 and 3")
    if source["bundle_sha256"] != panel.bundleHash or len(source["shards"]) != 4:
        raise ValueError("Unexpected source panel or student shard count")
    receipt = source["shards"][gpu]
    path = student_evidence.verify(sc.ROOT, sc.OUTPUT / "eval" / "new" / f"gpu-{gpu}.jsonl", receipt)
    worker = sc.history.digest([source["manifest_sha256"], "new", source["checkpoint"], gpu])
    planned = (row for row in panel.plan if sc.shardOf(row, 4) == gpu)
    yield from replay_cases(panel, planned, path, worker, receipt=receipt)
