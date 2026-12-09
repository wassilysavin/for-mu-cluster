"""Train reproducible FunctionGemma distillation rounds through the existing GPU runner."""

import base64
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from types import SimpleNamespace
import zlib

import diagnose
import history
import ledger
import run
from evaluation.functiongemma import decodeCalls
from private_runtime import ROOT, private_directory
from training.scenario_train import encode_native, staging_file, written_records
import week_train
from week_compare import WeeklySchedule


FORMAT = "gemprf-distillation-training-v1"
STORAGE_FORMAT = "gemprf-distillation-training-zlib-v1"
MAX_RAW_BYTES = 256 * 1024**2
BATCH_SIZE = 4
PILOT_UPDATES = 2
CHECKPOINT_INTERVAL = 10


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def record(path):
    return ledger.file_record(history.contained(path, ROOT), relative_to=ROOT)


def _reserve(directory, amount, reserve):
    if reserve is not None:
        reserve(amount)
    else:
        with diagnose.guarded_write(directory / "training.json", amount):
            pass


def _ordered_draws(index, draws, seed):
    require(type(draws) is int and draws >= len(index) and draws >= BATCH_SIZE
            and draws % BATCH_SIZE == 0, "Training draws must cover every case in complete batches of four")
    require(len(index) >= BATCH_SIZE, "At least four distinct admitted targets are required")
    return _cycle_rows(index, draws, seed, BATCH_SIZE)


def _cycle_rows(index, draws, seed, per_batch):
    require(draws >= len(index) and len(index) >= per_batch,
            "Group draws must cover every case without repeated targets in a batch")
    order = sorted(index.values(), key=lambda row: history.digest([seed, row[0]]))
    selected, batch, cursor = [], set(), 0
    while len(selected) < draws:
        row = order[cursor % len(order)]
        cursor += 1
        if row[0] in batch:
            continue
        selected.append(row)
        batch.add(row[0])
        if len(batch) == per_batch:
            batch.clear()
    return selected


def _grouped_draws(index, groups, draws, seed, group_draws):
    updates = draws // BATCH_SIZE
    require(set(groups.values()) == set(group_draws), "Training groups differ from the frozen group mix")
    selected, quotas = {}, {}
    for group, count in sorted(group_draws.items()):
        require(count % updates == 0, "Group draws require a fixed integral mix in each batch of four")
        quotas[group] = count // updates
        members = {cid: row for cid, row in index.items() if groups[cid] == group}
        selected[group] = _cycle_rows(members, count, history.digest([seed, group]), quotas[group])
    rows = []
    for update in range(updates):
        batch = [row for group, plan in selected.items()
                 for row in plan[update * quotas[group]:(update + 1) * quotas[group]]]
        batch.sort(key=lambda row: history.digest([seed, update, row[0]]))
        require(len(batch) == BATCH_SIZE and len({row[0] for row in batch}) == BATCH_SIZE,
                "Group mixing produced an incomplete or repeated batch")
        rows.extend(batch)
    return rows


@dataclass
class Prepared:
    asset: tuple
    schedule: WeeklySchedule
    pilot_schedule: WeeklySchedule
    exposure: dict
    binding: dict


class BoundedBytesIO(io.BytesIO):
    def write(self, data):
        require(self.tell() + len(data) <= MAX_RAW_BYTES, "Expanded training targets exceed the RAM limit")
        return super().write(data)


class PackedSchedule(WeeklySchedule):
    """Read immutable logical rows from RAM while the runner authenticates the JSON asset."""

    def __init__(self, path, rows, prefixes, raw):
        super().__init__(path, rows, prefixes)
        self._memory = io.BytesIO(raw)

    def batch(self, stream, offset, size):
        return super().batch(self._memory, offset, size)


def _read_asset(path, binding):
    require(path.stat().st_size <= 2 * MAX_RAW_BYTES, "Compressed training metadata exceeds its size limit")
    value = history.read(path)
    require(set(value) == {"format", "encoding", "binding", "raw_bytes", "raw_sha256", "payload"}
            and value["format"] == STORAGE_FORMAT and value["encoding"] == "zlib-base64",
            "Unknown training storage format")
    require(value["binding"] == binding, "Materialized targets belong to a different source")
    size = value["raw_bytes"]
    require(type(size) is int and 0 < size <= MAX_RAW_BYTES and isinstance(value["payload"], str),
            "Invalid expanded training size")
    try:
        compressed = base64.b64decode(value["payload"], validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, size + 1)
    except (ValueError, zlib.error) as error:
        raise ValueError("Invalid compressed training payload") from error
    require(len(raw) == size and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
            and sha256(raw).hexdigest() == value["raw_sha256"], "Expanded training payload changed")
    return raw


def _write_asset(path, raw, binding, reserve):
    value = {"format": STORAGE_FORMAT, "encoding": "zlib-base64", "binding": binding,
             "raw_bytes": len(raw), "raw_sha256": sha256(raw).hexdigest(),
             "payload": base64.b64encode(zlib.compress(raw, 9)).decode("ascii")}
    encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    _reserve(path.parent, len(encoded), reserve)
    with staging_file(path) as output:
        output.write(encoded)


def _scan(raw, binding, tokenizer):
    prefixes, index, groups, blocks, body = {}, {}, {}, [], sha256()
    with io.BytesIO(raw) as stream:
        header = stream.readline()
        require(json.loads(header) == {"type": "manifest", "format": FORMAT, "binding": binding},
                "Materialized targets belong to a different source")
        body.update(header)
        while True:
            position = stream.tell()
            line = stream.readline()
            require(line and line.endswith(b"\n"), "Incomplete materialized training file")
            row = json.loads(line)
            if row["type"] == "summary":
                require(row == {"type": "summary", "cases": len(index), "body_sha256": body.hexdigest()}
                        and not stream.read(1), "Training count or contents changed")
                return prefixes, index, groups
            body.update(line)
            if row["type"] == "developer_blocks":
                require(row["start"] == len(blocks), "Training prefix block order changed")
                blocks.extend(row["fragments"])
            elif row["type"] == "developer_prefix":
                text = "},{".join(blocks[i] for i in row["blocks"])
                require(row["sha256"] not in prefixes and week_train.text_hash(text) == row["sha256"],
                        "Training developer prefix changed")
                prefixes[row["sha256"]] = text
            else:
                require(row["type"] == "example" and row["split"] == "train"
                        and row["case_id"] not in index and row["prefix"] in prefixes,
                        "Unexpected or duplicated training target")
                tokens = week_train.unpack(row, prefixes, tokenizer)
                require(0 < row["prompt_tokens"] <= run.CONTEXT - run.TARGET_LIMIT
                        and 0 < row["target_tokens"] <= run.TARGET_LIMIT, "Training context exceeds the model limit")
                require(decodeCalls(row["target"]), "A training target requires a complete function batch")
                require(isinstance(row.get("group"), str) and row["group"], "Training group is missing")
                index[row["case_id"]] = (row["case_id"], position, len(tokens["input_ids"]),
                                         sha256(line).digest(), row["target_tokens"])
                groups[row["case_id"]] = row["group"]
                if len(index) % 500 == 0:
                    print(f"TRAIN verified {len(index)} targets", flush=True)


def prepare_examples(directory, examples, assets, *, draws, seed, binding, group_draws=None, reserve=None):
    """Freeze compact targets once; a resumed call verifies the supplied source binding."""
    directory = history.contained(directory, ROOT)
    private_directory(ROOT, directory.relative_to(ROOT))
    require(type(seed) is int and seed >= 0 and isinstance(binding, dict) and binding,
            "A seed and nonempty source receipt are required")
    require(type(draws) is int and draws >= BATCH_SIZE and draws % BATCH_SIZE == 0,
            "Training draws require complete batches of four")
    require(group_draws is None or isinstance(group_draws, dict) and group_draws
            and all(isinstance(group, str) and group and type(count) is int and count > 0
                    for group, count in group_draws.items()) and sum(group_draws.values()) == draws,
            "Group draws must be positive counts summing to all training presentations")
    tokenizer_path, tokenizer_receipt = assets["tokenizer"]
    require(record(tokenizer_path) == tokenizer_receipt, "Student tokenizer changed")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    frozen = {"source": binding, "tokenizer": tokenizer_receipt, "seed": seed, "draws": draws,
              "group_draws": group_draws}
    path = directory / "training.json"
    require(not path.is_symlink() and (not path.exists() or path.is_file() and path.stat().st_nlink == 1),
            "Training output must be a private regular file")
    if not path.exists():
        encode = encode_native(tokenizer)
        seen, prefixes, block_ids = set(), set(), {}
        with BoundedBytesIO() as output:
            write, body = written_records(output, None)
            write({"type": "manifest", "format": FORMAT, "binding": frozen})
            for value in examples:
                cid, prompt, target = value["case_id"], value["model_input"], value["target"]
                require(isinstance(cid, str) and cid and cid not in seen, "Duplicated admitted training case")
                require(isinstance(prompt, str) and isinstance(target, str) and decodeCalls(target),
                        "An admitted example requires its full native input and output")
                suffix = prompt[prompt.index(week_train.USER_TURN):]
                question = week_train.visible(suffix)["question"]
                source = {"case_id": cid, "model_input": prompt, "target": target, "question": question,
                          "calls": decodeCalls(target), "family_id": value.get("family_id", cid),
                          "group": value.get("group", "teacher"),
                          "history_origin": value.get("history_origin", "distilled"),
                          "ancestor_case_ids": value.get("ancestor_case_ids", [])}
                packed, prefix, _, _ = week_train.pack("distillation", source, encode(source))
                if packed["prefix"] not in prefixes:
                    references, additions, start = [], [], len(block_ids)
                    for fragment in prefix.split("},{"):
                        if fragment not in block_ids:
                            block_ids[fragment] = len(block_ids)
                            additions.append(fragment)
                        references.append(block_ids[fragment])
                    if additions:
                        write({"type": "developer_blocks", "start": start, "fragments": additions})
                    write({"type": "developer_prefix", "sha256": packed["prefix"], "blocks": references})
                    prefixes.add(packed["prefix"])
                write(packed)
                seen.add(cid)
                if len(seen) % 500 == 0:
                    print(f"TRAIN prepared {len(seen)} targets", flush=True)
            require(len(seen) >= BATCH_SIZE, "Too few admitted training targets")
            write({"type": "summary", "cases": len(seen), "body_sha256": body.hexdigest()})
            _write_asset(path, output.getvalue(), frozen, reserve)
    raw = _read_asset(path, frozen)
    prefixes, index, groups = _scan(raw, frozen, tokenizer)
    rows = (_ordered_draws(index, draws, seed) if group_draws is None
            else _grouped_draws(index, groups, draws, seed, group_draws))
    group_counts = {group: sum(groups[row[0]] == group for row in rows) for group in set(groups.values())}
    require(group_draws is None or group_counts == group_draws, "Training presentation mix changed")
    pilot_rows = (sorted(index.values(), key=lambda row: (-row[2], row[0]))[:BATCH_SIZE]
                  + sorted(index.values(), key=lambda row: (-row[4], row[0]))[:BATCH_SIZE])
    schedule = PackedSchedule(path, rows, prefixes, raw)
    pilot = PackedSchedule(path, pilot_rows, prefixes, raw)
    schedule.tokenizer = pilot.tokenizer = tokenizer
    exposure = {"distinct_cases": len(index), "presentations": len(rows), "updates": len(rows) // BATCH_SIZE,
                "raw_bytes": len(raw), "stored_bytes": path.stat().st_size,
                "group_draws": group_counts,
                "group_cases": {group: sum(value == group for value in groups.values()) for group in group_counts},
                "prompt_tokens": sum(row[2] - row[4] for row in rows),
                "target_tokens": sum(row[4] for row in rows), "schedule_sha256": schedule.sha256,
                "pilot_presentations": len(pilot_rows), "pilot_updates": PILOT_UPDATES,
                "loss": "mean cross entropy over all supervised completion tokens per batch"}
    return Prepared((path, record(path)), schedule, pilot, exposure, frozen)


def _identity(manifest, assets, prepared, hardware, arm, step, *, pilot):
    config = history.read(ROOT / "experiments.json")
    updates = PILOT_UPDATES if pilot else prepared.exposure["updates"]
    kind, name = ("pilot", "pilot") if pilot else ("comparison", arm)
    plan = prepared.pilot_schedule if pilot else prepared.schedule
    training = {"arm": name, "updates": updates}
    experiment = {"kind": kind, "training": training, "milestones": [] if pilot else [updates]}
    execution = {"mode": "four-replica-batch4-v1", "devices": [0, 1, 2, 3], "examples_per_update": BATCH_SIZE}
    dev = manifest.get("dev", assets.get("dev", (None, None))[1])
    require(isinstance(dev, dict) and isinstance(manifest.get("code"), dict),
            "Training requires frozen development and code receipts")
    identity = {"experiment_id": name, "architecture_id": config["architecture"]["id"],
                "architecture": config["architecture"], "code": manifest["code"], "runtime": hardware,
                "execution": execution, "initial_checkpoint": assets["initial_checkpoint"][1],
                "base": assets["base"][1], "tokenizer": assets["tokenizer"][1],
                "train": dict(prepared.asset[1], arm=name, rows=len(plan.rows), schedule_sha256=plan.sha256),
                "evaluation": dict(dev, split="DEV-HISTORY"),
                "distillation_manifest_sha256": history.digest(manifest),
                "recipe": {**config["recipe"], "initial_step": step, "examples_per_update": BATCH_SIZE,
                           "checkpoint_interval": CHECKPOINT_INTERVAL, "kind": kind, "training": training,
                           "milestones": experiment["milestones"],
                           "pilot": {"id": "pilot", "updates": PILOT_UPDATES},
                           "order": "source-bound deterministic mixed cycle"}}
    return identity, experiment


def _verify_checkpoint(path, identity, step):
    metadata = history.checkpoint_header(path)["__metadata__"]
    expected = {"identity_sha256": history.digest(identity),
                "initial_checkpoint_sha256": identity["initial_checkpoint"]["sha256"]}
    require(int(metadata["step"]) == step and json.loads(metadata["lineage"]) == expected,
            "Checkpoint cursor or lineage differs from this distillation stage")


def _pilot(directory, args, identity, experiment, assets, prepared, reserve, deadline):
    try:
        measurements = run.require_pilot(directory, args.run_id, identity)
    except (FileNotFoundError, ValueError):
        events = directory / args.run_id / "events.jsonl"
        if events.exists():
            for line in events.read_text().splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event["event"] == "pilot_reload_verified":
                    raise ValueError("Completed numerical pilot no longer matches its frozen source")
                if event["event"] == "pilot_numerical_audit" and any(
                        event["details"][name].get("passed") is not True for name in ("parallel", "sequential_repeat")):
                    raise RuntimeError("The saved numerical pilot failed; automatic retry is forbidden")
        args.restart_pilot = True
        _reserve(directory, 2 * run.checkpoint_budget(assets) + run.RUN_METADATA_BUDGET_BYTES, reserve)
        run.train(args, identity, experiment, assets, prepared.pilot_schedule, lease_held=True, deadline=deadline)
        measurements = run.require_pilot(directory, args.run_id, identity)
    require(len(measurements) == PILOT_UPDATES, "Pilot requires two complete audited updates")
    return {"checkpoint": record(directory / args.run_id / "checkpoint.safetensors"), "measurements": measurements}


def train_round(directory, *, arm, round_index, initial_checkpoint, parent_manifest, assets, prepared,
                hardware, seed=1729, deadline=None, optimizer_budget=None, reserve=None):
    """Run a parity pilot and one frozen round while the coordinator holds the execution lease."""
    require(arm in ("ordinary", "correction") and type(round_index) is int and round_index >= 0,
            "Invalid distillation arm or round")
    require(prepared.binding["seed"] == seed, "Training seed differs from the frozen schedule")
    directory = history.contained(directory, ROOT)
    private_directory(ROOT, directory.relative_to(ROOT))
    checkpoint_path, checkpoint_receipt = initial_checkpoint
    require(record(checkpoint_path) == checkpoint_receipt, "Starting student checkpoint changed")
    require(record(prepared.asset[0]) == prepared.asset[1], "Prepared training examples changed")
    metadata = history.checkpoint_header(checkpoint_path)["__metadata__"]
    step = int(metadata["step"])
    lineage = json.loads(metadata.get("lineage", "{}"))
    frozen_assets = {**assets, "initial_checkpoint": initial_checkpoint, "train": prepared.asset}
    name = f"{arm}-seed-{seed}-round-{round_index}"
    pilot_name = name + "-pilot"
    identity, experiment = _identity(parent_manifest, frozen_assets, prepared, hardware, name, step, pilot=False)
    pilot_identity, pilot_experiment = _identity(parent_manifest, frozen_assets, prepared, hardware, name, step, pilot=True)
    run.verify_frozen_inputs(identity, frozen_assets, ("base", "initial_checkpoint", "train", "tokenizer"))
    common = {"runs": directory, "devices": (0, 1, 2, 3), "pilot_run_id": pilot_name, "progress": True,
              "fork_lineage": lineage, "optimizer_budget": optimizer_budget}
    args = SimpleNamespace(**common, run_id=name, resume=(directory / name / "run.json").is_file())
    pilot_args = SimpleNamespace(**common, run_id=pilot_name, resume=(directory / pilot_name / "run.json").is_file())
    checkpoint_size = 2 * run.checkpoint_budget(frozen_assets) + run.RUN_METADATA_BUDGET_BYTES
    for schedule in (prepared.schedule, prepared.pilot_schedule):
        schedule.space_check = lambda: _reserve(directory, checkpoint_size, reserve)
    proof = _pilot(directory, pilot_args, pilot_identity, pilot_experiment, frozen_assets, prepared, reserve, deadline)
    run.require_pilot(directory, pilot_name, identity)
    final_step = step + prepared.exposure["updates"]
    output = directory / name / f"checkpoint-step-{final_step}.safetensors"
    if not output.exists():
        _reserve(directory, checkpoint_size, reserve)
        run.train(args, identity, experiment, frozen_assets, prepared.schedule,
                  until=prepared.exposure["updates"], lease_held=True, deadline=deadline)
    else:
        saved = history.read(directory / name / "run.json")
        require(saved["identity"] == identity and saved["identity_sha256"] == history.digest(identity),
                "Existing training run has a different identity")
    _verify_checkpoint(output, identity, final_step)
    result = {"checkpoint": record(output), "step": final_step, "initial_checkpoint": checkpoint_receipt,
              "identity_sha256": history.digest(identity), "training": prepared.asset[1],
              "exposure": prepared.exposure, "pilot": proof}
    diagnose.immutable(directory / (name + "-result.json"), result)
    return result
