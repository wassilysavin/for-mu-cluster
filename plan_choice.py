"""Compare frozen FunctionGemma decoding policies on fresh, closed-loop DEV dialogues."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock
from time import monotonic

import diagnose
import ledger
import run
import scenario_compare as scenario
from diagnostics import paired_teacher_cases, plan_panel
from diagnostics.plan_proposals import PlanProposer, TRAIN_SOURCES
from eval_tools.io import digest, require
from evaluation.functiongemma import decodeCalls, encodeCalls
from evaluation.schema import ContractError, canonical
from private_runtime import ROOT, private_directory
from qualify_reference import writable_file


NAME = "native-plan-choice-v1"
OUTPUT = ROOT / "runs" / NAME
ARMS = ("A", "B", "C")
TOP_K = 8
SCORE_STEPS = 384


def decode_batch(text):
    try:
        return decodeCalls(text)
    except ContractError:
        return None


class Decision:
    """Uses the same checkpoint and native prompt for greedy decoding and candidate scores."""

    def __init__(self, runtime, generate, tokenizer, proposer):
        self.runtime = runtime
        self.generate = generate
        self.tokenizer = tokenizer
        self.proposer = proposer
        self.greedy_cache = {}

    def predict(self, arm, view):
        from diagnostics.native_plan_scores import encode_native_plan, native_score_steps, score_native_plans

        prompt = view["prompt"]
        key = digest(prompt)
        if key not in self.greedy_cache:
            self.greedy_cache[key] = self.generate(prompt)
        greedy = self.greedy_cache[key]
        text = greedy["raw_text"]
        trace = {"greedy_ids": greedy["raw_ids"], "proposed": [], "ranked": [],
                 "scores": [], "winner": None, "score_steps": 0}
        if greedy.get("error") == "context_overflow":
            return {"error": "context_overflow"}, trace
        native = {k: greedy[k] for k in ("raw_ids", "raw_text", "complete")}
        if arm == "A":
            return native, trace

        calls = decode_batch(text) if greedy["complete"] else None
        proposed = self.proposer.propose(view["question"], view["state"], mode=arm, k=TOP_K, greedy=calls)
        trace["proposed"] = proposed
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        candidates, paths = [], []
        for program in proposed:
            completion = encodeCalls(program)
            if len(self.tokenizer.encode(completion, add_special_tokens=False).ids) > run.TARGET_LIMIT:
                continue
            _, ids = encode_native_plan(self.tokenizer, prompt, completion, prompt_ids=prompt_ids)
            if ids in paths:
                continue
            if native_score_steps([*paths, ids]) <= SCORE_STEPS:
                candidates.append(program)
                paths.append(ids)
        trace["ranked"] = candidates
        if not paths:
            return native, trace
        scored = score_native_plans(self.runtime, prompt_ids, paths, max_steps=SCORE_STEPS)
        winner = scored["winner"]
        trace.update(scores=scored["scores"], winner=winner, score_steps=scored["steps"])
        return encodeCalls(candidates[winner]), trace


def evaluate_one(arm, episode, decision):
    traces = []

    def predict(view):
        output, trace = decision.predict(arm, view)
        traces.append({**trace, "submitted": output})
        return output

    result = plan_panel.evaluate(predict, dialogue_ids=(episode,))
    for row, trace in zip(result["rows"], traces, strict=True):
        row["selection"] = trace
    return result


def experiment_identity(panel_hash, source, assets):
    files = {f["path"]: f for f in scenario.implementation()["files"]}
    additional = ("plan_choice.py", "diagnostics/plan_panel.py", "diagnostics/native_plan_scores.py",
                  "diagnostics/plan_proposals.py", "diagnostics/paired_teacher_cases.py",
                  "diagnostics/plan_choice_report.py")
    for name in additional:
        files[name] = scenario.file_info(ROOT / name)
    return {"name": NAME, "arms": list(ARMS), "top_k": TOP_K, "score_steps": SCORE_STEPS,
            "panel": panel_hash, "source": source["result"], "source_manifest_sha256": source["manifest_sha256"],
            "checkpoint": source["checkpoint"],
            "assets": assets, "train": [scenario.file_info(path) for path in TRAIN_SOURCES],
            "files": [files[k] for k in sorted(files)]}


def result_path(arm, episode):
    require(arm in ARMS and episode in plan_panel.dialogue_ids(), "Unknown evaluation arm or dialogue")
    return writable_file(OUTPUT / f"{arm}-{episode}.json")


def read_episode(arm, episode, binding):
    saved = diagnose.read(result_path(arm, episode))
    data = saved["evaluation"]
    require(saved["binding"] == binding and saved["arm"] == arm and saved["episode"] == episode
            and saved["sha256"] == digest(data), f"Invalid saved result for {arm}/{episode}")
    records = iter(data["rows"])
    def replay(view):
        record = next(records)
        require(record["prompt_sha256"] == digest(view["prompt"]), "Changed own-history prompt")
        trace = record["selection"]
        if trace["winner"] is not None:
            winner = trace["winner"]
            require(len(trace["scores"]) == len(trace["ranked"]) and
                    trace["scores"][winner] == max(trace["scores"]) and
                    trace["submitted"] == encodeCalls(trace["ranked"][winner]), "Invalid saved plan choice")
        return trace["submitted"]
    graded = plan_panel.evaluate(replay, dialogue_ids=(episode,))
    for row, original in zip(graded["rows"], data["rows"], strict=True):
        row["selection"] = original["selection"]
    require(data == graded, f"Saved own-history grades differ for {arm}/{episode}")
    return data


def original_control(gpu, original, source):
    cases = paired_teacher_cases.iter_shard(original, source, gpu)
    try:
        return next(c for c in cases if c.student["generation"].get("error") is None)
    finally:
        cases.close()


def control_record(case):
    return {"case_id": case.row["case_id"], "prompt_sha256": digest(case.prompt),
            "ids_sha256": digest(case.student["generation"]["raw_ids"])}


def check_greedy(gpu, original, source, generate):
    case = original_control(gpu, original, source)
    expected = case.student["generation"]
    actual = generate(case.prompt)
    require(all(actual.get(k) == expected.get(k) for k in ("raw_ids", "raw_text", "complete")),
            f"Greedy parity failed on saved new decision {case.row['case_id']}")
    return control_record(case)


def run_shards(ids, binding, checkpoint, assets, original, source):
    from tokenizers import Tokenizer

    stop = Event()
    progress_lock = Lock()
    todo = {gpu: [e for e in ids[gpu::4] if any(not result_path(a, e).exists() for a in ARMS)]
            for gpu in range(4)}
    remaining = sum(len(v) for v in todo.values())
    if not remaining:
        return
    proposer = PlanProposer.from_train(original.registry)

    def shard(gpu, episodes):
        if not episodes:
            return
        tokenizer = Tokenizer.from_file(str(ROOT / assets["tokenizer"]["path"]))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        runtime, generate = diagnose.student_provider(checkpoint, assets, gpu)
        try:
            require(runtime.step == scenario.END and runtime.tokenizer_sha256 == assets["tokenizer"]["sha256"],
                    "Expected the frozen new checkpoint and tokenizer")
            control = check_greedy(gpu, original, source, generate)
            diagnose.immutable(writable_file(OUTPUT / f"control-{gpu}.json"), {"binding": binding, **control})
            started = monotonic()
            for pos, episode in enumerate(episodes, 1):
                decision = Decision(runtime, generate, tokenizer, proposer)
                for arm in ARMS:
                    if stop.is_set():
                        return
                    path = result_path(arm, episode)
                    if not path.exists():
                        data = evaluate_one(arm, episode, decision)
                        diagnose.immutable(path, {"binding": binding, "arm": arm, "episode": episode,
                                                  "sha256": digest(data), "evaluation": data})
                seconds = (monotonic() - started) * (len(episodes) - pos) / pos
                with progress_lock:
                    print(f"[GPU {gpu}] {pos}/{len(episodes)} remaining-run dialogues complete,"
                          f" estimated {seconds / 60:.1f} min left on this GPU", flush=True)
        finally:
            runtime.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(shard, gpu, episodes) for gpu, episodes in todo.items() if episodes]
        try:
            for f in as_completed(futures):
                f.result()
        finally:
            stop.set()


def verified_inputs(source):
    data = diagnose.read(scenario.OUTPUT / "experiment.json")
    require(scenario.history.digest(data) == source["manifest_sha256"], "Original scenario manifest changed")
    require(scenario.student_evidence.inventory(data["code"]["files"])["model.py"] == scenario.file_info(ROOT / "model.py"),
            "Native runtime differs from the original scenario run")
    assets = {k: data["assets"][k] for k in ("base", "tokenizer", "registry")}
    for entry in assets.values():
        scenario.verified(entry)
    return assets, scenario.verified(source["checkpoint"])


def execute(report_only=False):
    from diagnostics.plan_choice_report import summarize, show

    ids = plan_panel.dialogue_ids()
    with ledger.execution_lease(ROOT / "runs"):
        print("Verifying original scenario evidence and new checkpoint.", flush=True)
        original, source = paired_teacher_cases.load_source()
        assets, checkpoint = verified_inputs(source)
        panel_hash = plan_panel.check_panel()["panel_sha256"]
        recipe = experiment_identity(panel_hash, source, assets)
        if report_only and not (OUTPUT / "result.json").is_file():
            raise ValueError("No complete native plan comparison report")
        private_directory(ROOT, OUTPUT.relative_to(ROOT))
        diagnose.ACTIVE_BUDGET = diagnose.DiskBudget(OUTPUT, create=True)
        try:
            manifest_path = writable_file(OUTPUT / "experiment.json")
            if report_only:
                manifest = diagnose.read(manifest_path)
                require(manifest["protocol"] == recipe, "Experiment inputs or implementation changed")
            else:
                manifest = diagnose.immutable(manifest_path, {"protocol": recipe, "hardware": run.four_gpu_identity()})
            binding = digest(manifest)
            if not report_only:
                run_shards(ids, binding, checkpoint, assets, original, source)
            for gpu in range(4):
                case = original_control(gpu, original, source)
                require(diagnose.read(writable_file(OUTPUT / f"control-{gpu}.json")) ==
                        {"binding": binding, **control_record(case)}, "Invalid saved greedy parity control")
            results = {a: [read_episode(a, ep, binding) for ep in ids] for a in ARMS}
            result = summarize(results, ids, panel_hash)
            diagnose.immutable(writable_file(OUTPUT / "result.json"), {"binding": binding, "result": result})
            show(result)
            print(f"Report: {OUTPUT / 'result.json'}")
        finally:
            diagnose.ACTIVE_BUDGET = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the fresh panel with its oracle, without model inference")
    mode.add_argument("--report", action="store_true", help="verify and print completed results on CPU")
    parser.add_argument("--gpus", choices=[4], type=int, default=4)
    args = parser.parse_args()
    if args.check:
        print(canonical(plan_panel.check_panel()))
    else:
        execute(report_only=args.report)


if __name__ == "__main__":
    main()
