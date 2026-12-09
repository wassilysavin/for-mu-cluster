"""Author a new open DEV from held-out bindings and explicit history requests."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random

from data_tools.transfer_contract import transferRegistry
from data_tools.transfer_split import normalize
from eval_tools.io import digest, require
from ledger import file_record
from training import scenario_dev as previous
from training.scenario_dev_author import atom_bank
from training.scenario_outside import QUESTIONS


ROOT = Path(__file__).resolve().parents[1]
ASSET = Path(__file__).with_name("dev-v1.json")
SEED = 982174
DESIGNS = previous.SEMANTIC_FAMILIES


def _calls(value, names):
    if isinstance(value, dict):
        if set(("name", "arguments")) <= value.keys() and value["name"] in names:
            yield value
        else:
            for item in value.values():
                yield from _calls(item, names)
    elif isinstance(value, list):
        for item in value:
            yield from _calls(item, names)


def exclusion_inputs():
    assets = ROOT / "assets"
    paths = {path for pattern in ("*dev*.json", "*dev*.jsonl", "*train*.json", "*train*.jsonl")
             for path in assets.glob(pattern)}
    paths.add(assets / "history-probe-v1.json")
    return sorted(paths)


def prior_pairs(names):
    pairs, receipts = set(), []
    for path in exclusion_inputs():
        receipts.append(file_record(path, relative_to=ROOT))
        groups = defaultdict(dict)

        def remember(value):
            if isinstance(value, dict):
                group = value.get("dialogue_id") or value.get("family_id") or value.get("root_id")
                if group is not None or ("question" in value and any(
                        key in value for key in ("initial_prefix", "prefix", "history", "turns"))):
                    key = str(group) if group is not None else digest(value)
                    for call in _calls(value, names):
                        groups[key][digest(call)] = call
                for item in value.values():
                    if isinstance(item, list) and item and all(
                            isinstance(call, dict) and {"name", "arguments"} <= call.keys() for call in item):
                        calls = list(_calls(item, names))
                        pairs.update(previous.pair_key(a, b) for a, b in combinations(calls, 2))
                    else:
                        remember(item)
            elif isinstance(value, list):
                for item in value:
                    remember(item)

        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    remember(json.loads(line))
        else:
            obj = json.loads(path.read_bytes())
            remember(obj)
            if "scenarios" in obj and "atoms" in obj:
                for case in obj["scenarios"]:
                    a, b = (obj["atoms"][index]["call"] for index in case["atoms"])
                    pairs.add(previous.pair_key(a, b))
        for group in groups.values():
            pairs.update(previous.pair_key(a, b) for a, b in combinations(group.values(), 2))
    return pairs, receipts


def dialogue(first, second, design, variant):
    """Keep the original policy meanings while authoring distinct request surfaces."""
    aq, a = first["question"], first["call"]
    bq, b = second["question"], second["call"]
    purpose = (
        "I am recording the decisions for a reproducibility check.",
        "These explanations will accompany a colleague's analysis notes.",
        "I want to understand the choices before signing off the methods.",
        "Please help me verify my interpretation of this GEM-pRF setup.",
    )[variant]
    x = previous.fresh(f"{purpose} {aq}", a)
    y = previous.fresh(f"There is also a separate scientific point. {bq}", b)
    both = previous.fresh(f"{purpose} Address both issues below in the stated sequence.\n{aq}\n{bq}", a, b)

    def repeat(exchange, part=1):
        wording = (
            f"Locate the response to user request number {exchange}. Copy scientific answer number {part}, "
            "with its qualifications, exactly as it was displayed.",
            f"For the answer to request {exchange}, I need a verbatim copy of scientific component {part}.",
            f"My reference is user request {exchange}, scientific answer {part}. Please reproduce that answer.",
            f"Return the displayed scientific answer in position {part} of your response to request {exchange}.",
        )[variant]
        return previous.ref(wording + " If that component was never displayed, ask which answer I mean.",
                            "repeat_answer", exchange, part=part)

    def quote(exchange):
        wording = (
            f"Give me a verbatim record of your complete response to user request {exchange}, including an error if one appeared.",
            f"Copy the whole message displayed after request {exchange}. Preserve any clarification or failure text.",
            f"I want the exact complete reply you displayed for request {exchange}, even if you could not answer it.",
            f"Please recover the original on-screen message for my request {exchange} without changing any of its wording.",
        )[variant]
        return previous.ref(wording, "quote", exchange)

    def amend(exchange, part, question, call):
        wording = (f"In the response to request {exchange}, revise only scientific answer {part}. "
                   f"The replacement must answer this question: {question} "
                   "If the addressed scientific answer is absent, give a fresh answer to the new question.")
        return previous.ref(wording, "replace", exchange, part=part, calls=[call])

    if design == "intake":
        return [x, y, repeat(1)], 1
    if design == "two_facts":
        return [both, repeat(1, 2), quote(1)], 1
    if design == "fresh_after_quote":
        return [x, y, quote(1), previous.fresh(f"Give a new scientific answer to the following question. {aq}", a)], 4
    if design == "repeat_part":
        return [both, y, repeat(1, 1 + variant % 2)], 3
    if design == "quote_exchange":
        return [both, repeat(1, 2), x, quote(1 + variant % 3)], 4
    if design == "revise":
        return [x, y, amend(1, 1, bq, b)], 3
    if design in ("original_after_revision", "revision_after_original"):
        changes = [x, y, amend(1, 1, bq, b)]
        return [*changes, repeat(1 if design == "original_after_revision" else 3)], 4
    if design == "retry":
        exchange, atom = (1, first) if variant % 2 else (2, second)
        question = (f"Try my request {exchange} again. Retry it if it failed, and otherwise provide a new answer. "
                    f"The original question was: {atom['question']}")
        return [x, y, previous.ref(question, "retry", exchange, calls=[atom["call"]])], 3
    if design == "exchange_four":
        return [x, y, quote(2), amend(2, 1, aq, a), y, repeat(4)], 6
    if design == "ambiguous":
        explicit = ("I need one of the scientific answers above but cannot identify its item or message. "
                    "Ask me to choose the answer I want.")
        implicit = ("I have lost the reference to that scientific answer in the preceding messages. "
                    "Could you show that answer again?")
        last = (explicit, {"kind": "ambiguous", "object_kind": "answer"}) if variant % 2 == 0 else (
            implicit, {"kind": "natural_ambiguous"})
        return [both, y, last], 3
    if design.startswith("pending"):
        require(a["name"] == "explain_boolean_effect", "The pending design requires a Boolean parameter")
        subject, value = a["arguments"]["subject"], a["arguments"]["value"]
        request = {"name": a["name"], "arguments": {"subject": subject, "_clarify": True, "_missing": ["value"]}}
        intro = previous.fresh(f"{purpose} Explain the Boolean effect of {subject}, but first ask me for its value "
                               "because I have not given that value.", request)
        target = 1 + variant % 2
        turns = [intro, y] if target == 1 else [y, intro]
        if design == "pending_resolve":
            follow = previous.ref(f"For the open Boolean-effect question about {subject} in reply {target}, "
                                  f"use the value {value}. If there is no such open question, answer this afresh: {aq}",
                                  design, target, function=a["name"], expected_subject=subject,
                                  values={"value": value}, fallback_calls=[a])
        elif design == "pending_cancel":
            follow = previous.ref(f"Withdraw my still-open Boolean-effect question about {subject} from reply {target}. "
                                  "If that item is no longer pending, ask which pending item I am addressing.",
                                  design, target, function=a["name"], expected_subject=subject)
        else:
            follow = previous.ref(f"Supersede the open Boolean-effect question about {subject} from reply {target}. "
                                  f"My replacement question is: {bq} "
                                  "If there is no matching open item, simply answer the replacement question.",
                                  "pending_supersede", target, function=a["name"], expected_subject=subject, calls=[b])
        return [*turns, follow], 3
    if design == "serial_science":
        return [y, previous.fresh(f"I also need an explanation of the following point. {aq}", a), repeat(2)], 2
    if design == "reverse_order":
        return [x, y, quote(2), previous.fresh(f"Give fresh answers to both issues in precisely this sequence.\n{bq}\n{aq}", b, a)], 4
    raise ValueError(f"Unknown distillation DEV design {design}")


def build():
    registry_bytes = previous.REGISTRY.read_bytes()
    source = json.loads(registry_bytes)
    registry = transferRegistry(source)
    atoms = atom_bank(source)
    names = {tool["name"] for tool in registry.tools}
    require(len(names) == 97 and {atom["call"]["name"] for atom in atoms} == names, "Incomplete scientific atom bank")
    excluded, inputs = prior_pairs(names)
    old = previous.load_panel()
    old_questions = {normalize(row["question"]) for row in old.plan}
    candidates = [(a, b) for a, b in combinations(range(len(atoms)), 2)
                  if atoms[a]["source"] != atoms[b]["source"]
                  and (key := previous.pair_key(atoms[a]["call"], atoms[b]["call"])) not in excluded
                  and int(key[:2], 16) % 4 == 0]
    random.Random(SEED).shuffle(candidates)
    coverage, selected, transcripts, used_pairs = Counter(), [], set(), set()
    for design in DESIGNS:
        for number in range(64):
            variant = number % 4
            possible = [i for i, (a, b) in enumerate(candidates)
                        if not design.startswith("pending")
                        or "explain_boolean_effect" in (atoms[a]["call"]["name"], atoms[b]["call"]["name"])]
            require(possible, f"No fresh scientific pairs for {design}")
            best = min(possible[:512], key=lambda i: sum(coverage[atoms[k]["call"]["name"]] for k in candidates[i]))
            a, b = candidates.pop(best)
            if design.startswith("pending") and atoms[b]["call"]["name"] == "explain_boolean_effect":
                a, b = b, a
            key = previous.pair_key(atoms[a]["call"], atoms[b]["call"])
            require(key not in used_pairs, "Repeated DEV scientific pair")
            used_pairs.add(key)
            turns, primary = dialogue(atoms[a], atoms[b], design, variant)
            words = tuple(normalize(question) for question, _ in turns)
            require(words not in transcripts and not old_questions.intersection(words), "Repeated DEV wording")
            transcripts.add(words)
            coverage.update((atoms[a]["call"]["name"], atoms[b]["call"]["name"]))
            selected.append({"atoms": [a, b], "design": design, "variant": variant})
    outside = ["For this separate request, please help with the following. " + question
               for question in QUESTIONS.strip().splitlines()]
    require(len(outside) == len(set(outside)) == 128 and set(coverage) == names, "Incomplete DEV coverage")
    return {"schema": 1, "registry_file_sha256": digest(registry_bytes),
            "registry_fingerprint": registry.fingerprint(), "seed": SEED,
            "provenance": {"kind": "developer_authored_systematic_compositions",
                           "atomic_science": "previously validated public registry bindings",
                           "history_templates": "new developer-authored wording over the existing public policy semantics",
                           "root_independence_verified": False, "scientific_review_independent": False,
                           "excluded_source_artifacts": inputs},
            "atoms": atoms, "scenarios": selected, "outside": outside,
            "coverage": dict(sorted(coverage.items())), "excluded_pairs": len(excluded)}


if __name__ == "__main__":
    payload = build()
    ASSET.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(ASSET.relative_to(ROOT), digest(ASSET.read_bytes()))
