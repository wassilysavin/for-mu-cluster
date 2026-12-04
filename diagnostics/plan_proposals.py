"""Generate bounded, executable FunctionGemma batches from TRAIN, source facts and visible history."""

from collections import defaultdict
from functools import lru_cache
from heapq import nsmallest
from itertools import islice, zip_longest
import json
import math
from pathlib import Path
import re

from data_tools.common import rows
from evaluation.dialogue import executeTurn
from evaluation.functiongemma import decodeCalls, encodeCalls
from evaluation.model_tools import compileModelCalls, modelTools
from evaluation.schema import ContractError, canonical
from evaluation.session import recoveryExchanges, sessionHistory


_ASSETS = Path(__file__).resolve().parents[1] / "assets"
TRAIN_SOURCES = (_ASSETS / "week-train-v2.jsonl", _ASSETS / "scenario-train-v1.jsonl")
_TRAIN_SHA = ("0d0c5e28ef54f598b3f72ebd09de6dd79a0f299d46b09a5d726536fa582cd198",
              "f5a6d4297fa296d5416afcbf538415463f2f805f9c8267044c2481faec0407f2")
_WORDS = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")
_SPLIT = re.compile(r"[;!?\n]+|\b(?:and then|then|also|and)\b", re.I)
_REFERENCE = re.compile(r"(?:e[1-9]\d*|t[1-9]\d*\.[cp][1-9]\d*)\Z")
_REF_FIELDS = {"target", "_replace", "_resolve", "_supersede"}
_ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
_ORD = r"(?:[1-9]\d*(?:st|nd|rd|th)?|" + "|".join(_ORDINALS) + ")"


def _terms(text):
    words = set(_WORDS.findall(text.casefold()))
    return words | {part for word in words for part in re.split(r"[._]", word)}


def _numbered(question, noun):
    hits = re.findall(rf"\b({_ORD})\s+{noun}\b", question)
    hits += re.findall(rf"\b{noun}\s+#?({_ORD})\b", question)
    return {_ORDINALS.index(x) + 1 if x in _ORDINALS else int(re.match(r"\d+", x)[0]) for x in hits}


class _Index:
    """Rank different phrasings of whole programs using an inverted lexical index."""

    def __init__(self, examples):
        self.postings = defaultdict(list)
        self.programs = []
        seen = set()
        lengths = []
        for question, calls in examples:
            terms = frozenset(_terms(question))
            key = canonical(calls)
            if not terms or not calls or (terms, key) in seen:
                continue
            seen.add((terms, key))
            index = len(self.programs)
            self.programs.append(key)
            lengths.append(terms)
            for term in terms:
                self.postings[term].append(index)
        self.idf = {t: math.log1p(len(lengths) / len(ids)) for t, ids in self.postings.items()}
        self.norms = [math.sqrt(sum(self.idf[t] ** 2 for t in sorted(terms))) for terms in lengths]

    @lru_cache(maxsize=256)
    def rank(self, question, limit):
        scores = defaultdict(float)
        for term in sorted(_terms(question)):
            if term in self.postings:
                weight = self.idf[term] ** 2
                for index in self.postings[term]:
                    scores[index] += weight
        best = {}
        for index, score in scores.items():
            key = self.programs[index]
            best[key] = max(best.get(key, 0), score / self.norms[index])
        return tuple(nsmallest(limit, best, key=lambda key: (-best[key], key)))


def _alternate(*streams):
    for group in zip_longest(*streams):
        yield from (x for x in group if x is not None)


class _Addresses:
    """Only public tool enums may supply an address, including when adapting TRAIN programs."""

    def __init__(self, tools, history, question):
        self.tools = tools
        self.positions = {}
        for index, ex in enumerate(history["exchanges"], 1):
            self.positions[ex["id"]] = (index, 0)
            for part, call in enumerate(ex.get("calls", []), 1):
                self.positions[call["id"]] = (index, part)
            for item in ex.get("clarifications", []):
                self.positions[item["id"]] = (index, 0)
        q = question.casefold()
        self.exchanges = _numbered(q, r"(?:exchange|request|reply|question|response)")
        self.parts = _numbered(q, r"(?:part|item|subanswer|answer)")
        self.literals = _terms(q)

    def order(self, ref):
        index, part = self.positions.get(ref, (0, 0))
        return (ref not in self.literals, index not in self.exchanges, part not in self.parts, -index, part)

    def variants(self, program, limit):
        # Preserve equal bindings across a batch; a multi-call replay may refer to two distinct answers.
        slots = {}
        for call in program:
            name, args = call["name"], call["arguments"]
            if name not in self.tools:
                return
            for field, raw in args.items():
                if field not in _REF_FIELDS or not isinstance(raw, str) or not _REFERENCE.fullmatch(raw):
                    continue
                values = self.tools[name].get(field, {}).get("enum", [])
                slots[raw] = slots.get(raw, set(values)).intersection(values)
        if not slots:
            yield program
            return
        maps = [{}]
        for raw, values in slots.items():
            ordered = sorted(values, key=lambda v: (*self.order(v), v != raw, v))
            maps = list(islice((dict(assign, **{raw: v}) for assign in maps for v in ordered
                               if v not in assign.values()), limit))
        # Include the observed donor assignment if all its addresses exist in this session.
        if all(raw in values for raw, values in slots.items()):
            maps.append({raw: raw for raw in slots})
        for assign in maps:
            yield [{"name": call["name"], "arguments": {
                f: assign.get(v, v) if f in _REF_FIELDS and isinstance(v, str) else v
                for f, v in call["arguments"].items()}} for call in program]


class PlanProposer:
    def __init__(self, registry, train_rows=()):
        self.registry = registry
        records = {r["id"]: r["question"] for r in registry.knowledge["records"]}
        examples = [(records[b["knowledge_id"]], [b["call"]]) for b in registry.contracts["bindings"]]
        for row in train_rows:
            if row.get("split", "train") != "train":
                raise ValueError("Only TRAIN examples may enter the proposal index")
            examples.append((row["question"], row["calls"]))
        self.index = _Index(examples)

    @classmethod
    def from_train(cls, registry):
        def examples():
            for row in rows(TRAIN_SOURCES[0], _TRAIN_SHA[0]):
                if row.get("type") == "example":
                    yield row
            for root in rows(TRAIN_SOURCES[1], _TRAIN_SHA[1]):
                for turn in root["turns"]:
                    if turn["policy"]["kind"] == "fresh":
                        yield {"question": turn["question"], "calls": turn["policy"]["calls"]}
        return cls(registry, examples())

    def _retrieved(self, question, addresses, width):
        return _alternate(*(addresses.variants(json.loads(key), width) for key in self.index.rank(question, width)))

    def _history(self, history, question, addresses, width):
        words = addresses.literals
        def by_ref(rows):
            return sorted(rows, key=lambda row: addresses.order(row["id"]))

        exchanges = by_ref(history["exchanges"])
        answers = by_ref([a for ex in exchanges for a in ex.get("calls", [])])
        pending = by_ref(history["pending"])

        def targets(name, records):
            return ([{"name": name, "arguments": {"target": row["id"]}}] for row in records)

        if words.intersection({"retry", "failed", "failure", "try"}):
            for ex in exchanges:
                if ex["outcome"] in ("error", "provider_error"):
                    retry = {"name": "retry_exchange", "arguments": {"target": ex["id"]}}
                    for key in self.index.rank(ex["user"], width):
                        yield [retry, *json.loads(key)]
        if words.intersection({"cancel", "drop", "withdraw", "discard"}):
            yield from targets("cancel_pending", pending)
        if words.intersection({"repeat", "show", "again", "replay", "restate", "verbatim", "part", "subanswer"}):
            items = targets("repeat_answer", answers)
            replies = targets("repeat_exchange", exchanges)
            prefer_items = words.intersection({"part", "item", "subanswer", "answer"})
            yield from _alternate(items, replies) if prefer_items else _alternate(replies, items)
        revise = bool(words.intersection({"change", "instead", "replace", "correct", "meant", "revise"}))
        if pending or (revise and answers):
            for key in self.index.rank(question, width):
                for donor in json.loads(key):
                    name, args = donor["name"], donor["arguments"]
                    if self.registry.tool(name) is None or any(k.startswith("_") for k in args):
                        continue
                    for p in pending:
                        if p["function"] == name:
                            values = {k: args[k] for k in p.get("missing", [p.get("slot")]) if k in args}
                            if values:
                                yield [{"name": name, "arguments": dict(values, _resolve=p["id"])}]
                        elif revise:
                            yield [{"name": name, "arguments": dict(args, _supersede=p["id"])}]
                    if revise:
                        for a in answers:
                            if a["name"] == name:
                                changes = {k: v for k, v in args.items() if v != a["arguments"].get(k)}
                                if changes:
                                    yield [{"name": "change_" + name, "arguments": {"target": a["id"], "changes": changes}}]
                            else:
                                yield [{"name": name, "arguments": dict(args, _replace=a["id"])}]

    def _composed(self, question, history, tools, width):
        # Each clause supplies its own ranked atoms. Extend partial batches in input order.
        parts = [s.strip(" ,.") for s in _SPLIT.split(question) if s.strip(" ,.")]
        if len(parts) < 2:
            return
        axes = []
        for section in parts:
            addresses = _Addresses(tools, history, section)
            atoms = {}
            contextual = self._history(history, section, addresses, width)
            for batch in _alternate(contextual, self._retrieved(section, addresses, width)):
                for call in batch:
                    atoms.setdefault(canonical(call), call)
                if len(atoms) >= width:
                    break
            if not atoms:
                return
            axes.append(list(atoms.values())[:width])
        beams = [(0, ())]
        for axis in axes:
            beams = nsmallest(width, ((score + rank, (*path, rank)) for score, path in beams
                                      for rank in range(len(axis))))
        for _, indices in beams:
            yield [axis[i] for axis, i in zip(axes, indices)]

    def propose(self, question, before, *, mode, k, greedy=None):
        if mode not in ("B", "C") or type(k) is not int or k < 1:
            raise ValueError("Use mode B or C and a positive integer k")
        if before.get("registry_id") != self.registry.fingerprint():
            raise ValueError("The session and proposal registry differ")
        history = sessionHistory(before)
        exchanges = recoveryExchanges(before)
        tools = {t["name"]: t["parameters"]["properties"] for t in modelTools(
            self.registry, before["semantic"], exchanges)}
        addresses = _Addresses(tools, history, question)
        width = max(8, k * 2)
        # Retain legal greedy in both arms. Every additional option is validated as a complete
        # transaction: validating single atoms would incorrectly remove retry prefixes.
        seen, result = set(), []

        def add(batch):
            try:
                output = encodeCalls(batch)
                if output in seen:
                    return
                seen.add(output)
                internal = compileModelCalls(self.registry, before["semantic"], batch, exchanges)
                if executeTurn(self.registry, before["semantic"], question, internal, exchanges)["ok"]:
                    result.append(batch)
            except ContractError:
                return

        greedy_options = ()
        if greedy is not None:
            try:
                parsed = decodeCalls(greedy if isinstance(greedy, str) else encodeCalls(greedy))
                add(parsed)
                greedy_options = addresses.variants(parsed, width)
            except ContractError:
                pass
        if len(result) == k:
            return result
        retrieved = self._retrieved(question, addresses, width)
        contextual = self._history(history, question, addresses, width)
        whole = _alternate(retrieved, contextual, greedy_options)
        options = _alternate(whole, self._composed(question, history, tools, width)) if mode == "C" else whole
        for option in options:
            if len(result) == k:
                break
            add(option)
        if len(result) < k:
            add([{"name": "decline_request", "arguments": {}}])
        return result
