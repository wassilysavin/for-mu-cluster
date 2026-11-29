"""Collect the displayed history for TRAIN continuations using the frozen parent."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from threading import Event

import diagnose
import history
import run
from data_tools.common import registry as training_registry
from diagnostics.new_fit_workers import LIMIT, STOP, append_record, validate_ids
from eval_tools.io import read_saved
from private_runtime import private_directory


GPUS = 4
ROOTS_PER_RECORD = 4


def replay_group(roots, saved, registry, walk, decode, generate, check):
    answers = {}
    rows = []
    if saved is not None and len(saved) != 2 * len(roots):
        raise ValueError("Unexpected number of turns in a saved TRAIN group")
    for root in roots:
        turns = walk(root, registry)
        current = next(turns)
        for index in range(2):
            check()
            cid, prompt = current
            if cid != root["turns"][index]["case_id"] or cid in answers:
                raise ValueError("Unexpected identity in TRAIN history")
            prompt_hash = sha256(prompt.encode("utf-8")).hexdigest()
            if saved is None:
                reply = generate(prompt)
                if reply.get("error") or reply.get("input_sha256") != prompt_hash:
                    raise ValueError(f"TRAIN generation failed or prompt changed at {cid}")
                ids = reply["raw_ids"]
            else:
                row = saved[len(rows)]
                if row["case_id"] != cid or row["prompt_sha256"] != prompt_hash:
                    raise ValueError(f"Saved TRAIN prompt changed at {cid}")
                ids = row["raw_ids"]
            validate_ids(ids)
            raw = decode(ids, skip_special_tokens=False)
            if saved is None and reply["raw_text"] != raw:
                raise ValueError(f"Tokenizer disagrees with parent output at {cid}")
            rows.append({"case_id": cid, "prompt_sha256": prompt_hash, "raw_ids": ids})
            complete = ids[-1] == STOP
            answers[cid] = {
                "prompt_sha256": prompt_hash, "raw_text": raw, "raw_ids": ids,
                "complete": complete, "finish_reason": "complete_batch" if complete else "length",
                "provider_kind": "functiongemma", "max_new_tokens": LIMIT,
            }
            try:
                current = turns.send(answers[cid])
            except StopIteration:
                if index == 0:
                    raise ValueError(f"Missing second TRAIN turn for {cid}") from None
            else:
                if index == 1:
                    raise ValueError(f"Unexpected third TRAIN generation for {cid}")
    return rows, answers


def collect_shard(path, roots, binding, registry, walk, decode, generate, check, space):
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise ValueError("Unexpected TRAIN rollout journal")
    # A final torn line can be repaired under the same writer lock used by appends.
    with space.writing(1):
        journal = read_saved(path)
    groups = range(0, len(roots), ROOTS_PER_RECORD)
    if len(journal) > len(groups):
        raise ValueError("Additional groups in the TRAIN journal")
    all_answers = {}
    for group, start in enumerate(groups):
        saved = None
        if group < len(journal):
            record = journal[group]
            value = {"binding": binding, "group": group, "rows": record["rows"]}
            if record != dict(value, sha256=history.digest(value)):
                raise ValueError("Invalid checksum or binding in saved TRAIN history")
            saved = value["rows"]
        rows, answers = replay_group(roots[start:start + ROOTS_PER_RECORD], saved, registry,
                                     walk, decode, generate, check)
        if saved is None:
            value = {"binding": binding, "group": group, "rows": rows}
            append_record(path, dict(value, sha256=history.digest(value)), space)
        all_answers.update(answers)
        if saved is None and (group % 16 == 0 or group + 1 == len(groups)):
            print(f"[TRAIN histories {path.stem}] {len(all_answers)}/{2 * len(roots)} turns", flush=True)
    return all_answers


def collect(directory, roots, checkpoint, assets, lease, binding, deadline, space):
    from tokenizers import Tokenizer
    from training.scenario_train import walk

    run.verify_worker_lease(run.ROOT / "runs", lease)
    registry = training_registry()
    tok = Tokenizer.from_file(str(assets["tokenizer"][0]))
    records = {key: pair[1] for key, pair in assets.items() if key in ("base", "tokenizer")}
    folder = private_directory(run.ROOT, (directory / "rollouts").relative_to(run.ROOT))
    stopped = Event()

    def check():
        if stopped.is_set():
            raise RuntimeError("TRAIN history collection interrupted")
        run.check_deadline(deadline)

    def shard(gpu):
        provider = None
        with ExitStack() as stack:
            def generate(prompt):
                nonlocal provider
                if provider is None:
                    runtime, provider = diagnose.student_provider(checkpoint, records, gpu)
                    stack.callback(runtime.close)
                    if runtime.step != 7991 or runtime.tokenizer_sha256 != records["tokenizer"]["sha256"]:
                        raise ValueError("TRAIN histories require the original parent and tokenizer")
                return provider(prompt)

            return collect_shard(folder / f"gpu-{gpu}.jsonl", roots[gpu::GPUS],
                                 history.digest([binding, gpu]), registry, walk, tok.decode,
                                 generate, check, space)

    result = {}
    with ThreadPoolExecutor(max_workers=GPUS) as pool:
        futures = [pool.submit(shard, gpu) for gpu in range(GPUS)]
        try:
            for future in as_completed(futures):
                result.update(future.result())
        finally:
            stopped.set()
    if len(result) != 2 * len(roots):
        raise ValueError("Incomplete or duplicate TRAIN histories")
    return result
