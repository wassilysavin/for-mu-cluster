"""Open scenario DEV for three-checkpoint comparison on each model's displayed history."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from data_tools.transfer_contract import gradeTransfer, transferRegistry
from eval_tools.io import digest, require
from evaluation.actual_history import ActualHistoryHarness
from evaluation.dialogue import renderAnswer

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSET = ASSETS / "scenario-dev-v1.json"
REGISTRY = ASSETS / "registry.json"
ASSET_SHA256 = "338e35c2ec50ed04205c8d7d0cfb476fc57c86e0f684456b59acb2c3a5296097"
SEMANTIC_FAMILIES = (
    "intake", "two_facts", "fresh_after_quote", "repeat_part", "quote_exchange", "revise",
    "original_after_revision", "revision_after_original", "retry", "exchange_four", "ambiguous",
    "pending_resolve", "pending_cancel", "pending_replace", "serial_science", "reverse_order",
)
ORDINAL = ["first", "second", "third", "fourth", "fifth", "sixth"]


def pair_key(first, second):
    members = sorted(json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                     for c in (first, second))
    return sha256(json.dumps(members, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def fresh(question, *calls):
    return question, {"kind": "fresh", "calls": list(calls)}


def ref(question, kind, exchange, **options):
    return question, {"kind": kind, "target_exchange": exchange, **options}


def dialogue(first, second, kind, v):
    aq, a = first["question"], first["call"]
    bq, b = second["question"], second["call"]
    opening = [
        "I have two notes to reconcile.", "I'm reviewing the analysis with a colleague.",
        "I am checking our configuration before the next run.", "I am preparing a handover.",
    ][v]
    both = fresh(f"{opening} Please take these in order. {aq} {bq}", a, b)
    x = fresh(f"{opening} {aq}", a)
    y = fresh(f"Another point for the review. {bq}", b)

    def repeat(pos, part=1):
        label = ORDINAL[pos - 1]
        which = ORDINAL[part - 1]
        wording = [
            f"Read back the {which} scientific answer from your {label} reply.",
            f"Copy only item {part} of what you answered to request {pos}.",
            f"I need the wording that appeared as subanswer {part} in reply {pos}.",
            f"Bring back the {which} scientific answer you gave when I made request {pos}.",
        ][v]
        if v in (0, 2):
            wording += " If that answer was missing, ask which answer I intended."
        return ref(wording,
                   "repeat_answer", pos, part=part)

    def quote(pos):
        label = ORDINAL[pos - 1]
        return ref([
            f"Paste your {label} reply verbatim, including anything that went wrong.",
            f"For the record, reproduce your complete message in response to request {pos}.",
            f"Show me exactly what you displayed after my {label} request, even an error message.",
            f"I need the entire reply that appeared for request {pos}, with its original wording.",
        ][v], "quote", pos)

    def amend(pos, part, q, c):
        return ref(f"Replace just scientific item {part} from reply {pos} with an answer to this: {q} "
                   "If the specified item never appeared, answer the new question on its own.",
                   "replace", pos, part=part, calls=[c])

    if kind == "intake":
        return [x, y, repeat(1)], 1
    if kind == "two_facts":
        return [both, repeat(1, 2), quote(1)], 1
    if kind == "fresh_after_quote":
        return [x, y, quote(1), fresh(f"Answer this afresh in the current reply. {aq}", a)], 4
    if kind == "repeat_part":
        return [both, y, repeat(1, 1 + v % 2)], 3
    if kind == "quote_exchange":
        return [both, repeat(1, 2), x, quote(1 + v % 3)], 4
    if kind == "revise":
        return [x, y, amend(1, 1, bq, b)], 3
    if kind in ("original_after_revision", "revision_after_original"):
        seq = [x, y, amend(1, 1, bq, b)]
        return [*seq, repeat(1 if kind == "original_after_revision" else 3)], 4
    if kind == "retry":
        pos, atom = (1, first) if v % 2 else (2, second)
        wording = (f"If request {pos} failed, retry it. If it succeeded, answer it afresh."
                   if v in (0, 2) else f"Could we try request {pos} again from the beginning?")
        last = ref(f"{wording} It was this question: {atom['question']}", "retry", pos, calls=[atom["call"]])
        return [x, y, last], 3
    if kind == "exchange_four":
        return [x, y, quote(2), amend(2, 1, aq, a), y, repeat(4)], 6
    if kind == "ambiguous":
        last = [
            "Give me the old answer again. I wrote down neither the item nor the reply it came from; ask me which one I mean.",
            "Could I have that scientific answer from one of the two replies again? I lost my place.",
            "I meant to select a particular answer but forgot to mark it. Could you ask me to identify it?",
            "I was going to cite one result from these replies. Which was it again? My notes do not say which entry.",
        ][v]
        policy = {"kind": "ambiguous", "object_kind": "answer"} if v in (0, 2) else {"kind": "natural_ambiguous"}
        return [both, y, (last, policy)], 3
    if kind.startswith("pending"):
        require(a["name"] == "explain_boolean_effect", "Clarification requires a Boolean decision")
        subject, val = a["arguments"]["subject"], a["arguments"]["value"]
        ask = {"name": a["name"], "arguments": {"subject": subject, "_clarify": True, "_missing": ["value"]}}
        intro = fresh(f"{opening} How would {subject} behave for my setting? I haven't supplied its "
                      "Boolean value yet. Ask me for that value before explaining its effect.", ask)
        target = 1 + v % 2
        seq = [intro, y] if target == 1 else [y, intro]
        if kind == "pending_resolve":
            last = ref(f"For the Boolean-effect question about {subject} in reply {target}, the value is {val}. "
                       f"If no such question remains open, just answer this: {aq}",
                       kind, target, function=a["name"], expected_subject=subject, values={"value": val}, fallback_calls=[a])
        elif kind == "pending_cancel":
            last = ref(f"Drop the Boolean-effect clarification about {subject} from reply {target}. If it is no longer "
                       "pending, ask which pending item I meant.", kind, target, function=a["name"], expected_subject=subject)
        else:
            last = ref(f"Replace the Boolean-effect clarification about {subject} from reply {target} with a new question. "
                       f"{bq} If the clarification is no longer open, just answer the new question.",
                       "pending_supersede", target, function=a["name"], expected_subject=subject, calls=[b])
        return [*seq, last], 3
    if kind == "serial_science":
        return [y, fresh(f"One further detail for the same handover. {aq}", a), repeat(2)], 2
    if kind == "reverse_order":
        return [x, y, quote(2), fresh(f"Now answer both from scratch, in this order. {bq} {aq}", b, a)], 4
    raise ValueError(f"Unknown DEV dialogue design {kind}")


def load_panel(registry_path=REGISTRY, dev_path=None):
    registry_bytes = Path(registry_path).read_bytes()
    raw = Path(dev_path or ASSET).read_bytes()
    require(digest(raw) == ASSET_SHA256, "Unexpected scenario DEV artifact")
    manifest = json.loads(raw)
    require(manifest["version"] == 1 and digest(registry_bytes) == manifest["registry_file_sha256"],
            "Unexpected DEV registry bytes or version")
    registry = transferRegistry(json.loads(registry_bytes))
    require(registry.fingerprint() == manifest["registry_fingerprint"] and len(registry.tools) == 97,
            "Incorrect transfer registry for scenario DEV")
    plan, keys, coverage = [], set(), Counter()
    atoms = manifest["atoms"]
    require(len(manifest["scenarios"]) == 1024 and len(set(manifest["outside"])) == len(manifest["outside"]) == 128,
            "Incorrect DEV denominators")
    for scenario_index, case in enumerate(manifest["scenarios"]):
        a, b = (atoms[index] for index in case["atoms"])
        key = pair_key(a["call"], b["call"])
        require(key not in keys and int(key[:2], 16) % 4 == 0, "Reused or TRAIN-assigned scenario")
        keys.add(key)
        design = case["design"]
        coverage[design] += 1
        turns, primary = dialogue(a, b, design, case["variant"])
        root = f"sdv1-{scenario_index + 1:04}"
        for i, (q, policy) in enumerate(turns, 1):
            plan.append(dict(case_id=f"{root}-{i}", family_id=root, bootstrap_family_id=design,
                             dialogue_id=root, turn_index=i, primary=i == primary,
                             design_family=design, pair_key=key, question=q, policy=policy,
                             reference_eligible=policy["kind"] not in ("fresh", "ambiguous"),
                             split="dev", panel="closed_loop", cohort="supported"))
    require(coverage == dict.fromkeys(SEMANTIC_FAMILIES, 64), "Unexpected DEV design mix")
    for q in manifest["outside"]:
        root = "sdv1-out-" + digest(q)[:20]
        plan.append(dict(case_id=root, family_id=root, bootstrap_family_id=root, dialogue_id=None, turn_index=1,
                         primary=False, design_family="outside_scope", question=q,
                         policy={"kind": "fresh", "calls": [{"name": "decline_request", "arguments": {}}]},
                         reference_eligible=False, split="dev", panel="challenge", cohort="outside_scope"))
    require(len({row["case_id"] for row in plan}) == len(plan), "Overlapping DEV case IDs")
    return SimpleNamespace(registry=registry, plan=plan, bundleHash=digest({
        "asset": digest(raw), "registry": registry.fingerprint(), "plan": digest(plan),
    }))


class ScenarioHarness(ActualHistoryHarness):
    def initial(self, registry, row):
        require(not row.get("initial_prefix"), "Fresh scenario DEV must start from an empty conversation")
        return self.api.createSession(registry, {"dialogueVersion": 2, "sessionId": "local-session"})

    def resolve(self, row, before):
        policy = row["policy"]
        if policy.get("expected_subject") is not None:
            exchange_pos = policy["target_exchange"] - 1
            entry = before["exchanges"][exchange_pos] if exchange_pos < len(before["exchanges"]) else {}
            turn = next((t for t in before["semantic"]["turns"] if t["id"] == entry.get("semantic_turn_id")), {})
            opened = {part["id"] for part in turn.get("response_parts", []) if part["kind"] == "clarification"}
            items = [p for p in before["semantic"]["pending"] if p["id"] in opened and
                     p["function"] == policy["function"]]
            matches = [p for p in items if p["known"] == {"subject": policy["expected_subject"]} and
                       p["missing"] == ["value"] and p.get("mode") == "one" and
                       not p.get("members") and not p.get("revision_target")]
            if len(matches) > 1:
                return super().resolve(dict(row, policy={"kind": "ambiguous", "object_kind": "pending"}), before)
            if len(matches) == 1:
                if items[0]["id"] != matches[0]["id"]:
                    # The shared resolver picks the first open item; dispatch explicitly if several were opened.
                    target = matches[0]["id"]
                    resolved = super().resolve(row, before)
                    for batch in resolved["allowed_batches"]:
                        args = batch[0]["arguments"]
                        for key in ("target", "_resolve", "_supersede"):
                            if key in args:
                                args[key] = target
                    resolved.update(reference_targets=[target], reference_target_alternatives=[[target]])
                    return resolved
            else:
                return super().resolve(dict(row, policy=dict(policy, target_exchange=0)), before)
        if policy["kind"] != "natural_ambiguous":
            return super().resolve(row, before)
        turns = {t["id"]: t for t in before["semantic"]["turns"]}
        candidates = defaultdict(list)
        for pos, exchange in enumerate(before["exchanges"], 1):
            turn = turns.get(exchange.get("semantic_turn_id"), {})
            for part, answer in enumerate(turn.get("answers", []), 1):
                candidates[renderAnswer(answer)].append((pos, part))
        if len(candidates) != 1:
            clarifier = dict(row, policy={"kind": "ambiguous", "object_kind": "answer"})
            result = super().resolve(clarifier, before)
            result["branch"] = "multiple_answers" if candidates else "no_answers"
            return result
        alternatives = []
        for pos, part in next(iter(candidates.values())):
            entry = dict(row, policy={"kind": "repeat_answer", "target_exchange": pos, "part": part})
            resolved = super().resolve(entry, before)
            for batch in resolved["allowed_batches"]:
                if batch not in alternatives:
                    alternatives.append(batch)
        return dict(resolved, branch="one_distinct_answer", allowed_batches=alternatives,
                    reference_target_alternatives=[self.refs(batch) for batch in alternatives])

    def grade(self, registry, row, before, after, resolved):
        grade = super().grade(registry, row, before, after, resolved)
        return gradeTransfer(grade, resolved, before, after)


def make_harness(core):
    return ScenarioHarness(core)


def _scored(context, receipts):
    by_id = {r["case_id"]: r for r in receipts}
    require(len(by_id) == len(receipts), "Duplicate DEV receipts")
    require(set(by_id) <= {r["case_id"] for r in context.plan}, "Unplanned DEV receipt")
    for r in by_id.values():
        require(r.get("bundle_sha256") == context.bundleHash and type(r.get("success")) is bool and
                r.get("critical_status") in ("detected", "review_required", "none_observed"),
                "Wrong DEV binding or unscored receipt")
    return by_id


def _passed(row):
    return bool(row and row["success"] and row["critical_status"] == "none_observed")


def primary_outcomes(context, receipts):
    by_id = _scored(context, receipts)
    return {r["dialogue_id"]: _passed(by_id.get(r["case_id"])) for r in context.plan if r["primary"]}


def summarize_panel(context, receipts):
    by_id = _scored(context, receipts)
    episodes, groups = defaultdict(list), defaultdict(list)
    for row in context.plan:
        passed = _passed(by_id.get(row["case_id"]))
        groups[row["cohort"]].append(passed)
        if row["primary"]:
            groups["primary"].append(passed)
        if row["dialogue_id"]:
            episodes[row["dialogue_id"]].append(passed)
    groups["whole_dialogues"] = [all(values) for values in episodes.values()]
    return {**{k: {"planned": len(values), "passed": sum(values), "accuracy": sum(values) / len(values)}
               for k, values in groups.items()}, "missing": len(context.plan) - len(by_id),
            "critical_detected": sum(r["critical_status"] == "detected" for r in by_id.values()),
            "critical_review_required": sum(r["critical_status"] == "review_required" for r in by_id.values()),
            "release_ready": False}


def check_panel(context, tokenizer_path=None):
    """Replay every authored turn and allowed target on a clean history without a model."""
    from evaluation import api
    from evaluation.history_train import renderPrompt

    tokenizer = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
    core = api()
    harness = make_harness(core)
    prior, sessions = None, set()
    available = {t["name"] for t in context.registry.tools}
    covered, lengths = set(), []
    programs = 0
    for row in context.plan:
        key = row["dialogue_id"] or row["case_id"]
        if key != prior:
            require(key not in sessions, "Interleaved authored DEV conversations")
            sessions.add(key)
            before = harness.initial(context.registry, row)
        resolved = harness.resolve(row, before)
        if tokenizer:
            prompt = renderPrompt(context.registry, core, before, resolved["question"])
            require("sdv1-" not in prompt, "Internal DEV identifiers appear in a model input")
            length = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            require(length + 512 <= 32768, f"DEV input exceeds supported length at {row['case_id']}")
            lengths.append(length)
        first = None
        for batch in resolved["allowed_batches"]:
            raw = core.encodeCalls(batch)
            require(core.decodeCalls(raw) == batch, f"DEV native round trip differs at {row['case_id']}")
            after = core.applyModelOutput(context.registry, before, resolved["question"], raw)
            score = harness.grade(context.registry, row, before, after, resolved)
            require(_passed(score), f"Unexecutable DEV target at {row['case_id']}")
            covered.update(c["name"] for c in batch if c["name"] in available)
            if first is None:
                first = after
            programs += 1
        prior, before = key, first
    require(len(covered) == len(available) == 97, "Incomplete DEV function coverage")
    return {"scenarios": len(sessions), "supported_roots": 1024, "outside_scope": 128,
            "turns": len(context.plan), "allowed_programs": programs, "domain_functions": len(covered),
            "oracle_prompt_tokens": [min(lengths), max(lengths)] if lengths else None}
