"""Compare ordinary teacher demonstrations with corrections on current student histories."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import diagnose
import distill_training
from distillation import data, dev_storage, records, scoring
from diagnostics.paired_teacher_cases import load_source
from eval_tools.io import digest, require
import history
import ledger
from private_runtime import ROOT
from qualify_reference import writable_file
import run
import scenario_compare as scenario
import teacher38
import week_train


NAME = "distillation-correction-v1"
OUTPUT = ROOT / "runs" / NAME
ARMS = ("ordinary", "correction")
ROUNDS, SEED = 2, 1729
WARMUP_PER_SHARD = 16
MAX_RECORD_BYTES = 2 * 1024**2
_NATIVE_TOKENIZER = None
_NATIVE_LOCK = Lock()


def directory(path):
    return diagnose.directory(Path(path).relative_to(ROOT))


def file(path):
    return ledger.file_record(history.contained(path, ROOT), relative_to=ROOT)


def save(path, value):
    return diagnose.immutable(writable_file(path), value)


def freeze(inputs, source, assets):
    paths = {r["path"] for r in scenario.implementation()["files"]}
    paths.update({"distill_compare.py", "distill_training.py", "teacher38.py",
                  "diagnostics/paired_teacher_cases.py", "diagnostics/paired_qwen_runtime.py",
                  "qwen_transport.py", "assets/teacher38-backend.json"})
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT / "distillation").glob("*.py"))
    code = ledger.code_record(ROOT, sorted(paths))
    path = OUTPUT / "experiment.json"
    previous = diagnose.read(path) if path.exists() else None
    if previous and code["files"] == previous["code"]["files"]:
        code = previous["code"]
    value = {"schema": 1, "protocol": NAME, "code": code, "source": source, "inputs": inputs.receipts,
             "teacher": teacher38.expected_identity(), "assets": {k: v[1] for k, v in assets.items()},
             "dev": inputs.receipts["dev"], "bundle_sha256": inputs.panel.bundleHash,
             "plan_sha256": digest(inputs.panel.plan), "rounds": ROUNDS, "seed": SEED,
             "roots": len(inputs.roots), "turns_per_root": 3,
             "teacher_warmup": {"roots_per_shard": WARMUP_PER_SHARD, "minimum_transport_rate": 0.9,
                                "minimum_admitted_roots": 1},
             "minimum_paired_root_coverage": 0.25, "minimum_workflow_coverage": 0.1,
             "draws_per_round": 4 * len(inputs.roots), "updates_per_arm_round": len(inputs.roots),
             "common_replay_draws": len(inputs.replay_ids), "scenario_draws": 3 * len(inputs.roots),
             "batch_mix": {"scenario": 3, "scientific_replay": 1},
             "loss": "unchanged token-weighted batch cross entropy", "teacher_targets": "complete native action batches",
             "storage": {"training": "whole-stream zlib in JSON; random access from bounded host RAM",
                         "observations": "lossless compressed JSON records",
                         "teacher_tokens": "uint32 little-endian; raw text reproduced with pinned tokenizer"},
             "ordinary": "one frozen teacher rollout pool; paired-admissible root subset per round",
             "correction": "refresh current correction student trajectories before every round; fixed student prefixes",
             "admission": "both teachers pass every turn of the same root by full answer and state",
             "independently_sampled_scenario_families": False, "confirmatory": False, "release_ready": False,
             "hardware": previous["hardware"] if previous else run.four_gpu_identity()}
    return save(path, value)


def envelope(row):
    return records.envelope(row, max_bytes=MAX_RECORD_BYTES)


def unpack(value):
    return records.unpack(value, max_bytes=MAX_RECORD_BYTES)


def shard(root):
    return int(digest(root["root_id"])[:8], 16) % 4


def journal_rows(path):
    for row in diagnose.recover_jsonl(writable_file(path)):
        yield unpack(row)


def phase_binding(manifest, phase, checkpoint):
    return digest({"manifest": digest(manifest), "phase": phase, "checkpoint": checkpoint})


def grade_record(frame, generation, registry):
    global _NATIVE_TOKENIZER
    observation = data.grade(frame, generation, registry)
    bounds = None
    eligible = observation["admitted"]
    if eligible:
        with _NATIVE_LOCK:
            if _NATIVE_TOKENIZER is None:
                _NATIVE_TOKENIZER = week_train.load_tokenizer()
        native = data.native_generation(generation)["raw_text"]
        target = data.api().encodeCalls(data.decodeCalls(native))
        prompt_ids = _NATIVE_TOKENIZER.encode(frame.prompt, add_special_tokens=False).ids
        target_ids = _NATIVE_TOKENIZER.encode(target, add_special_tokens=False).ids
        eligible = (len(prompt_ids) + run.TARGET_LIMIT <= run.CONTEXT
                    and 0 < len(target_ids) <= run.TARGET_LIMIT and target_ids[-1] == 50)
        bounds = {"prompt_tokens": len(prompt_ids), "target_tokens": len(target_ids), "eligible": eligible}
    return {"case_id": frame.row["case_id"], "prompt_sha256": digest(frame.prompt),
            "before_sha256": digest(frame.before), "admitted": eligible, "native_bounds": bounds,
            "answer_state_verified": observation["admitted"],
            "score": {key: observation[key] for key in
                      ("success", "critical_status", "critical_category", "failure_category")}}


def replay_root(root, registry, *, generate, verify, saved=None, student=None, binding):
    require(saved is None or saved["root_id"] == root["root_id"] and saved["binding"] == binding,
            "Rollout root belongs to another phase")
    if saved is not None:
        require(len(saved["turns"]) == len(root["turns"]), "Saved rollout root is incomplete")
    if student is not None:
        require(student["root_id"] == root["root_id"] and len(student["turns"]) == len(root["turns"]),
                "Missing complete student history")
    frames = data.trajectory(root, registry)
    frame = next(frames)
    turns = []
    for index in range(len(root["turns"])):
        raw = saved["turns"][index]["generation"] if saved is not None else generate(frame.prompt)
        verify(raw, frame.prompt)
        record = {**grade_record(frame, raw, registry), "generation": raw}
        if saved is not None:
            require(record == saved["turns"][index], "Saved rollout answer, state or score does not reproduce")
        turns.append(record)
        if index + 1 < len(root["turns"]):
            context_generation = student["turns"][index]["generation"] if student is not None else raw
            frame = frames.send(data.native_generation(context_generation))
    return {"root_id": root["root_id"], "binding": binding, "turns": turns}


def collect_phase(inputs, manifest, phase, checkpoint, *, generate=None, verify=None, student=None, limit=None):
    path = directory(OUTPUT / phase)
    binding = phase_binding(manifest, phase, checkpoint)
    completed = writable_file(path / "complete.json")
    outputs = {}
    stop = Event()

    def worker(gpu):
        planned = [root for root in inputs.roots if shard(root) == gpu]
        journal = writable_file(path / f"gpu-{gpu}.jsonl")
        saved = list(journal_rows(journal))
        require(len(saved) <= len(planned), "Too many saved rollout roots")
        if limit is not None:
            planned, saved = planned[:limit], saved[:limit]
        provider, runtime = None, None
        start = None
        try:
            if verify is None:
                tokenizer = week_train.load_tokenizer()
                def verify_student(raw, prompt):
                    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                    if len(prompt_ids) + 512 > 32768:
                        require(raw.get("error") == "context_overflow" and raw.get("raw_ids") == []
                                and raw.get("raw_text") == "" and raw.get("complete") is False,
                                "Invalid student overflow receipt")
                        return
                    require(raw.get("input_sha256") == digest(prompt), "Student prompt binding changed")
                    ids = raw["raw_ids"]
                    require(ids and len(ids) <= 512 and all(type(i) is int and 0 <= i < 262144 for i in ids),
                            "Invalid saved student token IDs")
                    require(raw["raw_text"] == tokenizer.decode(ids, skip_special_tokens=False)
                            and raw["complete"] is (ids[-1] == 50)
                            and raw["finish_reason"] == ("complete_batch" if ids[-1] == 50 else "length"),
                            "Student token boundaries changed")
                check = verify_student
            else:
                check = verify
            with journal.open("ab") as stream:
                for index, root in enumerate(planned):
                    if stop.is_set():
                        raise RuntimeError("Rollout interrupted after another worker failed")
                    previous = saved[index] if index < len(saved) else None
                    if previous is None and generate is None and provider is None:
                        runtime, provider = diagnose.student_provider(scenario.verified(checkpoint),
                                                                     manifest["assets"], gpu)
                    generator = generate if generate is not None else provider
                    observed = replay_root(root, inputs.registry, generate=generator, verify=check, saved=previous,
                                           student=student.get(root["root_id"]) if student is not None else None,
                                           binding=binding)
                    outputs[root["root_id"]] = observed
                    if previous is None:
                        diagnose.append_observation(stream, envelope(observed))
                        if start is None:
                            start = monotonic()
                        count = index + 1 - len(saved)
                        if count == 1 or count % 25 == 0 or index + 1 == len(planned):
                            eta = ""
                            if count >= 25:
                                hours = (monotonic() - start) / max(1, count - 1) * (len(planned) - index - 1) / 3600
                                eta = f", about {hours:.1f} h remaining on this shard"
                            print(f"[{phase} shard {gpu}] {index + 1}/{len(planned)} roots{eta}", flush=True)
        finally:
            if runtime is not None:
                runtime.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu) for gpu in range(4)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
    gc.collect()
    release_cuda()
    expected = (len(inputs.roots) if limit is None else
                sum(min(limit, sum(shard(root) == gpu for root in inputs.roots)) for gpu in range(4)))
    require(len(outputs) == expected, "Rollout phase incomplete")
    proof = {"binding": binding, "roots": len(outputs),
             "shards": [file(path / f"gpu-{gpu}.jsonl") for gpu in range(4)],
             "turns": sum(len(root["turns"]) for root in outputs.values()),
             "answer_state_verified_turns": sum(turn["answer_state_verified"] for root in outputs.values()
                                                for turn in root["turns"]),
             "admitted_turns": sum(turn["admitted"] for root in outputs.values() for turn in root["turns"])}
    if limit is None:
        save(completed, proof)
    return outputs, proof


def qualify_teacher(outputs, manifest):
    turns = [turn for root in outputs.values() for turn in root["turns"]]
    count = sum(turn["generation"].get("transport_valid") is True for turn in turns)
    roots = sum(all(turn["admitted"] for turn in root["turns"]) for root in outputs.values())
    value = {"roots": len(outputs), "turns": len(turns), "valid_native_batches": count,
             "admitted_roots": roots, "admitted_turns": sum(turn["admitted"] for turn in turns),
             "raw_roots_sha256": digest([outputs[key] for key in sorted(outputs)])}
    save(OUTPUT / "teacher-warmup.json", value)
    gate = manifest["teacher_warmup"]
    require(turns and count / len(turns) >= gate["minimum_transport_rate"]
            and roots >= gate["minimum_admitted_roots"],
            f"Teacher transport warmup failed: {count}/{len(turns)} valid batches, {roots} verified roots. "
            "Student training has not started; raw replies remain saved.")
    print(f"Teacher warmup: {count}/{len(turns)} valid batches; {roots}/{len(outputs)} verified roots. "
          "These saved replies are reused in the full collection.", flush=True)
    return value


def release_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_initialized():
        for gpu in range(torch.cuda.device_count()):
            with torch.cuda.device(gpu):
                torch.cuda.empty_cache()


class TeacherWeights:
    def __init__(self, receipt):
        self.receipt, self.stack, self.fd = receipt, ExitStack(), None

    def __enter__(self):
        return self

    def get(self):
        if self.fd is None:
            identity = teacher38.prepare(admit_download=reserve)
            require(identity == self.receipt, "Teacher download identity changed")
            print("Streaming the pinned 29.05 GB teacher into anonymous host RAM; no weight file is saved.", flush=True)
            self.fd = self.stack.enter_context(teacher38.weights(self.receipt))
        return self.fd

    def __exit__(self, *error):
        self.stack.__exit__(*error)
        self.fd = None


class Teacher:
    def __init__(self, receipt, lease_fd, *, weights=None):
        self.receipt = receipt
        self.stack = ExitStack()
        self.runtime = None
        self.lock = Lock()
        self.tokenizer = None
        self.lease_fd = lease_fd
        self.weights = weights or self.stack.enter_context(TeacherWeights(receipt))
        self.failed = False

    def __enter__(self):
        return self

    def start(self):
        with self.lock:
            require(not self.failed, "Teacher startup already failed; saved results remain available")
            if self.runtime is None:
                try:
                    fd = self.weights.get()
                    print("Starting the Qwen3.8 teacher on all four GPUs.", flush=True)
                    self.runtime = self.stack.enter_context(teacher38.Runtime(self.receipt, fd,
                                                                             lease_fd=self.lease_fd))
                    self.tokenizer = self.runtime.tokenizer
                except BaseException:
                    self.failed = True
                    self.stack.close()
                    raise
        return self.runtime

    def generate(self, prompt):
        return self.start().generate_record(prompt)

    def verify(self, record, prompt):
        with self.lock:
            if self.tokenizer is None:
                self.tokenizer = teacher38.load_tokenizer(self.receipt)
            teacher38.verify_record(record, prompt=prompt, identity=self.receipt, tokenizer=self.tokenizer)

    def __exit__(self, *error):
        self.stack.__exit__(*error)
        self.runtime = None
        release_cuda()


def paired_roots(inputs, ordinary, correction, student):
    selected, missing = [], []
    corrections, first_errors = 0, {}
    workflows = {}
    for root in inputs.roots:
        rid = root["root_id"]
        group = workflows.setdefault(root["workflow"], {"planned": 0, "admitted": 0})
        group["planned"] += 1
        left, right, attempts = ordinary[rid]["turns"], correction[rid]["turns"], student[rid]["turns"]
        require([r["case_id"] for r in left] == [r["case_id"] for r in right] ==
                [r["case_id"] for r in attempts], "A/B root cases differ")
        errors = [i for i, row in enumerate(attempts) if not row["admitted"]]
        if errors:
            first_errors[rid] = errors[0] + 1
        if all(r["admitted"] for r in left + right):
            selected.append(rid)
            group["admitted"] += 1
            corrections += len(errors)
        else:
            missing.append({"root_id": rid, "ordinary_failed": [t["case_id"] for t in left if not t["admitted"]],
                            "correction_failed": [t["case_id"] for t in right if not t["admitted"]]})
    return {"selected_root_ids": selected, "unadmitted": missing, "first_student_error": first_errors,
            "admitted_corrections": corrections, "planned_roots": len(inputs.roots), "by_workflow": workflows}


def require_admission(admission, manifest):
    selected, planned = len(admission["selected_root_ids"]), admission["planned_roots"]
    sparse = [name for name, row in admission["by_workflow"].items()
              if row["admitted"] / row["planned"] < manifest["minimum_workflow_coverage"]]
    require(planned and selected / planned >= manifest["minimum_paired_root_coverage"] and not sparse,
            f"Verified paired TRAIN coverage is too small: {selected}/{planned} roots; sparse workflows {sparse}. "
            "This round was not trained. All teacher replies and rejected targets remain saved.")


def examples(inputs, ordinary, correction, student, admission, arm):
    root_ids = set(admission["selected_root_ids"])
    chosen = ordinary if arm == "ordinary" else correction
    for root in inputs.roots:
        rid = root["root_id"]
        if rid not in root_ids:
            continue
        frames = data.trajectory(root, inputs.registry)
        frame = next(frames)
        for index, turn in enumerate(chosen[rid]["turns"]):
            yield {**data.target(frame, turn["generation"], inputs.registry), "group": "scenario",
                   "history_origin": "teacher" if arm == "ordinary" else "current_student"}
            if index < len(root["turns"]) - 1:
                trajectory = chosen[rid] if arm == "ordinary" else student[rid]
                frame = frames.send(data.native_generation(trajectory["turns"][index]["generation"]))
    for row, prefix in data.replay_examples(inputs):
        yield {"case_id": "replay-" + row["case_id"], "family_id": row.get("family_id", row["case_id"]),
               "model_input": prefix + row["input_suffix"], "target": row["target"],
               "group": "scientific_replay", "history_origin": "common_frozen_replay"}


def evaluate(inputs, manifest, name, checkpoint, *, cached_only=False):
    path = directory(OUTPUT / "eval" / name)
    completed = path / "result.json"
    require(not cached_only or completed.is_file(), "Completed DEV publication is missing; no model was launched")
    if completed.exists():
        previous = diagnose.read(completed)
        require(previous["checkpoint"] == checkpoint, "Completed DEV checkpoint changed")
        for receipt in previous["shards"]:
            scenario.verified(receipt)
        cached_only = True
    binding = digest(manifest)
    stop = Event()

    def worker(gpu):
        provider, runtime = None, None
        def generate(prompt):
            nonlocal provider, runtime
            require(not cached_only, "Completed DEV evidence is missing; no model was launched")
            if provider is None:
                runtime, provider = diagnose.student_provider(scenario.verified(checkpoint), manifest["assets"], gpu)
            return provider(prompt)
        def check():
            if stop.is_set():
                raise RuntimeError("DEV interrupted")
        try:
            dev_storage.replay_shard(inputs.panel, path / f"gpu-{gpu}.jsonl", name, gpu,
                                  digest([binding, name, checkpoint, gpu]), generate, check)
        finally:
            if runtime is not None:
                runtime.close()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu) for gpu in range(4)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
    release_cuda()
    if not completed.exists():
        dev_storage.compact_shards(path)
    rows, result = dev_storage.collect_scores(inputs.panel, path, name, checkpoint, binding)
    save(completed, result)
    if not cached_only:
        print_model(name, result)
    return rows, result


def reserve(amount):
    with diagnose.ACTIVE_BUDGET.writing(amount):
        pass


def completed_report(inputs, manifest):
    result = diagnose.read(OUTPUT / "result.json")
    require(result["manifest_sha256"] == digest(manifest) and result["status"] == "complete"
            and len(result["rounds"]) == ROUNDS, "Completed experiment manifest changed")
    for receipt in result["evidence"]:
        scenario.verified(receipt)
    rows = {}
    for name, saved in result["models"].items():
        scenario.verified(saved["checkpoint"])
        rows[name], computed = evaluate(inputs, manifest, name, saved["checkpoint"], cached_only=True)
        require(saved == computed, "Completed DEV result does not reproduce")
    for item in result["rounds"]:
        number = item["round"]
        compared = scoring.paired(inputs.panel, rows[f"ordinary-round-{number}"],
                                  rows[f"correction-round-{number}"])
        require(compared == item["paired"], "Completed A/B comparison does not reproduce")
        for arm in ARMS:
            baseline = scoring.paired(inputs.panel, rows["baseline"], rows[f"{arm}-round-{number}"])
            require(baseline == item["versus_baseline"][arm], "Baseline comparison changed")
    return result


def print_model(name, row):
    score = row["scores"]
    print(f"{name}: primary {score['primary']['passed']}/{score['primary']['planned']}; "
          f"dialogues {score['whole_dialogues']['passed']}/{score['whole_dialogues']['planned']}; "
          f"outside {score['outside_scope']['passed']}/{score['outside_scope']['planned']}; "
          f"critical {score['critical_detected']}; unresolved {score['critical_review_required']}", flush=True)


def print_round(item):
    comparison = item["paired"]["primary"]
    print(f"Round {item['round']}: correction minus ordinary {comparison['gains']} gains, "
          f"{comparison['losses']} losses; {comparison['delta'] * 100:+.1f} pp; "
          f"accepted roots {item['admission']['accepted_roots']}/{item['admission']['planned_roots']}; "
          f"verified corrections {item['admission']['admitted_corrections']}", flush=True)
    interval = comparison["family_bootstrap_95"]
    low, high = interval["lower"], interval["upper"]
    print(f"  Design-family bootstrap 95% [{low * 100:+.1f}, {high * 100:+.1f}] pp; "
          f"new critical primary flags {len(comparison['new_critical_cases'])}", flush=True)


def show(result):
    print(f"Distillation A/B: {result['status']}; {len(result['rounds'])} round(s).")
    for name, row in result["models"].items():
        print_model(name, row)
    for item in result["rounds"]:
        print_round(item)
    print(f"Report: {OUTPUT / 'result.json'}")


def execute(report_only=False, check=False):
    inputs = data.load_inputs()
    if check:
        print(json.dumps(data.check_panel(), sort_keys=True))
        return
    with ledger.execution_lease(ROOT / "runs") as lease:
        print("Verifying the completed starting checkpoint and all saved source observations.", flush=True)
        _, source = load_source()
        directory(OUTPUT)
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT, create=True,
                                                     cache_roots=(*diagnose.reference_model.CACHE_ROOTS, teacher38.CACHE_ROOT))
        resources = ExitStack()
        try:
            assets = scenario.inputs()[0]
            manifest = freeze(inputs, source, assets)
            if (OUTPUT / "result.json").exists():
                result = completed_report(inputs, manifest)
                show(result)
                return
            require(not report_only, "No completed distillation A/B result")
            require(run.four_gpu_identity() == manifest["hardware"], "The four-GPU allocation changed")
            checkpoints = {arm: source["checkpoint"] for arm in ARMS}
            weights = resources.enter_context(TeacherWeights(manifest["teacher"]))
            rows, models = {}, {}
            rows["baseline"], models["baseline"] = evaluate(inputs, manifest, "baseline", source["checkpoint"])
            with Teacher(manifest["teacher"], lease, weights=weights) as teacher:
                warmup, _ = collect_phase(inputs, manifest, "ordinary", source["checkpoint"],
                                         generate=teacher.generate, verify=teacher.verify, limit=WARMUP_PER_SHARD)
                qualify_teacher(warmup, manifest)
                ordinary, ordinary_proof = collect_phase(inputs, manifest, "ordinary", source["checkpoint"],
                                                         generate=teacher.generate, verify=teacher.verify)
            rounds = []
            for number in range(ROUNDS):
                phase = f"round-{number + 1}"
                student, student_proof = collect_phase(inputs, manifest, phase + "/student", checkpoints["correction"])
                with Teacher(manifest["teacher"], lease, weights=weights) as teacher:
                    corrections, correction_proof = collect_phase(inputs, manifest, phase + "/teacher",
                                                                  checkpoints["correction"], generate=teacher.generate,
                                                                  verify=teacher.verify, student=student)
                admission = paired_roots(inputs, ordinary, corrections, student)
                admitted_path = directory(OUTPUT / phase) / "admission.json"
                save(admitted_path, admission)
                require_admission(admission, manifest)
                training = {}
                for arm in ARMS:
                    folder = directory(OUTPUT / phase / arm)
                    initial = checkpoints[arm]
                    prepared = distill_training.prepare_examples(folder,
                        examples(inputs, ordinary, corrections, student, admission, arm), assets,
                        draws=manifest["draws_per_round"], seed=SEED + number,
                        group_draws={"scenario": manifest["scenario_draws"],
                                     "scientific_replay": manifest["common_replay_draws"]},
                        binding={"manifest": digest(manifest), "admission": file(admitted_path), "arm": arm, "round": number,
                                 "teacher": ordinary_proof if arm == "ordinary" else correction_proof,
                                 "student": student_proof},
                        reserve=reserve)
                    training[arm] = distill_training.train_round(directory(OUTPUT / "jobs"), arm=arm, round_index=number,
                        initial_checkpoint=(scenario.verified(initial), initial), parent_manifest=manifest, assets=assets,
                        prepared=prepared, hardware=manifest["hardware"], seed=SEED + number, reserve=reserve)
                    checkpoints[arm] = training[arm]["checkpoint"]
                    name = f"{arm}-round-{number + 1}"
                    rows[name], models[name] = evaluate(inputs, manifest, name, checkpoints[arm])
                require(training["ordinary"]["exposure"]["presentations"] ==
                        training["correction"]["exposure"]["presentations"] == manifest["draws_per_round"],
                        "A/B training exposure differs")
                for arm in ARMS:
                    require(training[arm]["exposure"]["updates"] == manifest["updates_per_arm_round"],
                            "A/B optimizer update counts differ")
                comparison = scoring.paired(inputs.panel, rows[f"ordinary-round-{number + 1}"],
                                            rows[f"correction-round-{number + 1}"])
                item = {"round": number + 1, "training": training, "paired": comparison,
                        "versus_baseline": {arm: scoring.paired(inputs.panel, rows["baseline"],
                            rows[f"{arm}-round-{number + 1}"]) for arm in ARMS},
                        "rollouts": {"student": student_proof, "teacher": correction_proof},
                        "admission": {"accepted_roots": len(admission["selected_root_ids"]),
                                      "planned_roots": len(inputs.roots), "admitted_corrections": admission["admitted_corrections"],
                                      "by_workflow": admission["by_workflow"],
                                      "file": file(admitted_path)}}
                save(OUTPUT / phase / "result.json", item)
                rounds.append(item)
                print_round(item)
            result = {"status": "complete", "protocol": NAME, "manifest_sha256": digest(manifest),
                      "models": models, "rounds": rounds, "release_ready": False, "confirmatory": False,
                      "ordinary_rollout": ordinary_proof,
                      "evidence": [file(path) for path in sorted(OUTPUT.rglob("*")) if path.is_file()
                                   and path.suffix in (".json", ".jsonl", ".safetensors")
                                   and path != OUTPUT / "result.json"],
                      "raw_teacher_targets_verified": True, "independent_scientific_review_complete": False}
            save(OUTPUT / "result.json", result)
            show(result)
        finally:
            resources.close()
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=4, choices=[4])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    execute(args.report, args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}")
