"""Small open English dialogue DEV for comparing planners on their own histories.

Labels were written for this diagnostic. The same final question appears on both
sides of three controls. This panel is public development data, not acceptance.
"""

from copy import deepcopy
from functools import lru_cache
import json
import re
from types import SimpleNamespace

from data_tools.transfer_contract import transferRegistry
from eval_tools.io import digest
from evaluation import api
from evaluation.history_train import renderPrompt
from evaluation.model_tools import modelTools
from evaluation.session import recordIncompleteModelOutput, recordProviderFailure, sessionHistory
from training.scenario_dev import REGISTRY, make_harness, summarize_panel


def call(name, **args):
    return {"name": name, "arguments": args}


def fresh(question, *calls):
    return question, {"kind": "fresh", "calls": list(calls)}


def addressed(question, kind, exchange, **options):
    return question, {"kind": kind, "target_exchange": exchange, **options}


def matching(subject, reference):
    return call("explain_parameter_data_matching", subject=subject, reference=reference)


def toggle(subject, value):
    return call("explain_boolean_effect", subject=subject, value=value)


def dialogues():
    width = matching("width", "stimulus_file_width")
    height = matching("height", "stimulus_file_height")
    tr = matching("TR", "fmri_acquisition_repetition_time")
    postfix = call("explain_filename_format", subject="custom_filename_postfix")
    date = call("explain_filename_format", subject="prepend_date")
    label = call("compare_label_literals", subject="sub", left="1", right="01")
    decline = call("decline_request")
    quote = "I lost the line about participant labels. Paste your entire reply to that request exactly as shown."
    second = "I only copied half the list. Read back the second scientific item from your first reply. If it never appeared, ask me to identify the item."
    resolve = "My note says false. Close the outstanding write_debug_info question with that value, or explain its effect directly if nothing is open."
    ask_debug = call("explain_boolean_effect", subject="write_debug_info", _clarify=True, _missing=["value"])
    debug_open = fresh("I need the effect of write_debug_info for the setting on our sheet, but I have not given you the switch position. Ask me for it first.", ask_debug)
    debug_resolve = {"function": "explain_boolean_effect", "expected_subject": "write_debug_info",
                     "values": {"value": False}, "fallback_calls": [toggle("write_debug_info", False)]}
    return (
        ("labels-early", "exchange_lookup", (
            fresh("In the participant field, does a literal 1 match a literal 01?", label),
            fresh("For the suffix shown at the end of our filenames, how is custom_filename_postfix formatted?", postfix),
            addressed(quote, "quote", 1))),
        ("labels-late", "exchange_lookup", (
            fresh("How does the software format the date supplied by prepend_date in a name?", date),
            fresh("Someone entered 1 and another person entered 01. Are these two participant label strings equivalent?", label),
            addressed(quote, "quote", 2))),
        ("axes-wh", "component_order", (
            fresh("Looking at the stimulus array, what must the configured width agree with? After that, tell me what the configured height must agree with.", width, height),
            addressed(second, "repeat_answer", 1, part=2))),
        ("axes-hw", "component_order", (
            fresh("I am checking dimensions against my movie. Start with what height has to match, then tell me what width has to match.", height, width),
            addressed(second, "repeat_answer", 1, part=2))),
        ("debug-open", "pending_status", (
            debug_open,
            fresh("While I look that up, what acquisition quantity should the TR entry match?", tr),
            addressed(resolve, "pending_resolve", 1, **debug_resolve))),
        ("debug-closed", "pending_status", (
            fresh("The write_debug_info box was checked. Explain what happens with that switch on.", toggle("write_debug_info", True)),
            fresh("One thing for the scan log: what measured timing quantity does the TR field need to agree with?", tr),
            addressed(resolve, "pending_resolve", 1, **debug_resolve))),
        ("dated-revision", "scoped_revision", (
            fresh("For today's filenames I need the date format from prepend_date, followed separately by the custom postfix format.", date, postfix),
            addressed("Change just the first scientific item of your opening reply to an explanation of what turning normalize off does. Leave the other item alone. If there was no first scientific answer, answer the normalization question directly.", "replace", 1, part=1, calls=[toggle("normalize", False)]),
            addressed("My collaborator wants the complete message you originally displayed before that correction. Could you quote it word for word, even if it reported a failure?", "quote", 1))),
        ("redo-matching", "retry", (
            fresh("Which file dimension does height in this configuration have to match?", height),
            addressed("Take another run at that first height-matching question. If it failed, retry the same request; otherwise give me the answer again as a fresh explanation.", "retry", 1, calls=[height]))),
        ("cancel-debug", "cancel", (
            fresh("I want an explanation of my write_debug_info setting. I haven't said which value I selected; could you ask what I picked?", ask_debug),
            addressed("Scratch the unanswered write_debug_info clarification from my first message. If there isn't such an open question, ask me which one I wanted to drop.", "pending_cancel", 1, function="explain_boolean_effect", expected_subject="write_debug_info"))),
        ("mixed-calendar", "mixed_scope", (
            fresh("First explain what normalize set to true does. Then reserve a meeting room for Wednesday afternoon.", toggle("normalize", True), decline),
            addressed("Could you quote that whole previous reply for the minutes, including the part about my other request?", "quote", 1))),
        ("no-travel", "outside_scope", (
            fresh("Please book a window seat on the overnight train to Ljubljana.", decline),
            fresh("Back to my fMRI run: which measured acquisition timing should I compare against TR?", tr))),
        ("unclear-item", "ambiguous_reference", (
            fresh("Please cover the format of the custom filename suffix and then the format of the date prefix.", postfix, date),
            ("I need one of the scientific explanations again, but my note does not say which one. Help me identify which answer to copy.", {"kind": "natural_ambiguous"}))),
    )


def dialogue_ids():
    return tuple(identifier for identifier, _, _ in dialogues())


@lru_cache(maxsize=1)
def _context():
    registry = transferRegistry(json.loads(REGISTRY.read_bytes()))
    plan = []
    for identifier, family, turns in dialogues():
        for i, (q, policy) in enumerate(turns, 1):
            only_outside = policy.get("calls") == [call("decline_request")]
            plan.append(dict(case_id=f"{identifier}.{i}", dialogue_id=identifier, family_id=family,
                             bootstrap_family_id=family, turn_index=i, question=q, policy=policy,
                             primary=i == len(turns), panel="closed_loop",
                             cohort="outside_scope" if only_outside else "supported",
                             reference_eligible=policy["kind"] not in ("fresh", "ambiguous")))
    return registry, plan, digest({"registry": registry.fingerprint(), "plan": plan, "version": 1})


def panel_sha256():
    return _context()[2]


def _selected(ids):
    all_ids = dialogue_ids()
    if ids is None:
        return set(all_ids)
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or set(ids) - set(all_ids):
        raise ValueError("Select one or more distinct planned dialogue IDs")
    return set(ids)


def _apply(registry, state, question, value, decode, core):
    if isinstance(value, dict):
        if value.get("error") in ("inference_failed", "context_overflow"):
            return recordProviderFailure(registry, state, question, value["error"])
        text, ids, complete = value.get("raw_text"), value.get("raw_ids"), value.get("complete")
        if (not isinstance(text, str) or not isinstance(ids, list) or type(complete) is not bool
                or not 1 <= len(ids) <= 512 or any(type(i) is not int or not 0 <= i < 262144 for i in ids)
                or complete != (ids[-1] == 50) or 50 in ids[:-1]):
            raise ValueError("Invalid native generation receipt")
        if not complete:
            return recordIncompleteModelOutput(registry, state, question, text, ids)
        value = text
    if isinstance(value, (tuple, list)):
        ids = list(value)
        if decode is None or any(type(i) is not int or not 0 <= i < 262144 for i in ids) or len(ids) > 512:
            raise ValueError("Raw token outputs need a decoder and at most 512 native token IDs")
        value = decode(ids)
        if ids and 50 not in ids:
            return recordIncompleteModelOutput(registry, state, question, value, ids)
    if not isinstance(value, str):
        raise TypeError("predict must return a native string, token IDs, or a supported provider error")
    return core.applyModelOutput(registry, state, question, value)


def _resolve(harness, row, state):
    resolved = harness.resolve(row, state)
    # A full-message quotation and a scientific item have different addresses
    # afterward, even if their rendered text is identical on this turn.
    if row["policy"]["kind"] in ("repeat_answer", "quote") and resolved["branch"] == "present":
        batches = resolved["allowed_batches"][:1]
        return dict(resolved, allowed_batches=batches,
                    reference_target_alternatives=[harness.refs(batches[0])])
    return resolved


def evaluate(predict, *, decode=None, dialogue_ids=None):
    """Call predict(view) exactly once per selected turn, advancing its own reply."""
    registry, plan, fingerprint = _context()
    selected = _selected(dialogue_ids)
    plan = [r for r in plan if r["dialogue_id"] in selected]
    core = api()
    harness = make_harness(core)
    rows = []
    for row in plan:
        if row["turn_index"] == 1:
            state = harness.initial(registry, row)
        q = row["question"]
        prompt = renderPrompt(registry, core, state, q)
        tools = modelTools(registry, state["semantic"], state["exchanges"])
        view = dict(question=q, history=sessionHistory(state), prompt=prompt,
                    tools=deepcopy(tools), state=deepcopy(state))
        result = predict(view)
        after = _apply(registry, state, q, result, decode, core)
        resolved = _resolve(harness, row, state)
        grade = harness.grade(registry, row, state, after, resolved)
        ex = after["exchanges"][-1]
        rows.append(dict(grade, bundle_sha256=fingerprint, question=q,
                         prompt_sha256=digest(prompt),
                         before_visible_history_sha256=resolved["before_visible_history_sha256"],
                         allowed_batches=resolved["allowed_batches"], selected_calls=ex.get("model_calls"),
                         raw_output=ex.get("raw_output"), generation=ex.get("generation"),
                         assistant=ex["assistant"], outcome=ex["outcome"],
                         error_code=ex.get("error_code")))
        state = after
    summary = summarize_panel(SimpleNamespace(plan=plan, bundleHash=fingerprint), rows)
    return dict(panel_sha256=fingerprint, summary=summary, rows=rows)


def check_panel():
    """Execute every declared alternative and verify history-sensitive control labels."""
    registry, plan, fingerprint = _context()
    core = api()
    harness = make_harness(core)
    controls = {}
    alternatives = 0
    for row in plan:
        if row["turn_index"] == 1:
            state = harness.initial(registry, row)
        resolved = _resolve(harness, row, state)
        first = None
        for batch in resolved["allowed_batches"]:
            raw = core.encodeCalls(batch)
            if core.decodeCalls(raw) != batch:
                raise ValueError(f"Native round-trip failed at {row['case_id']}")
            after = core.applyModelOutput(registry, state, row["question"], raw)
            grade = harness.grade(registry, row, state, after, resolved)
            if not grade["success"] or grade["critical_status"] != "none_observed":
                raise ValueError(f"Invalid panel oracle at {row['case_id']}")
            first = first or after
            alternatives += 1
        state = first
        if row["primary"] and row["family_id"] in ("exchange_lookup", "component_order", "pending_status"):
            controls.setdefault(row["family_id"], []).append(
                (row["question"], resolved["allowed_batches"][0], state["exchanges"][-1]["assistant"]))
    for family, ((q1, a1, text1), (q2, a2, text2)) in controls.items():
        if q1 != q2 or (a1 == a2 and text1 == text2):
            raise ValueError(f"Counterfactual pair does not distinguish histories in {family}")
    return dict(panel_sha256=fingerprint, dialogues=len(dialogue_ids()), turns=len(plan),
                executed_alternatives=alternatives, counterfactual_pairs=len(controls),
                verification="oracle_replay_only")


def check_open_overlap(directory=None):
    """Check normalized phrasing against shipped open TRAIN/DEV questions and prompts.

    Semantic and operation overlap is expected. No sealed files are opened.
    JSONL is streamed to avoid materializing historical training prompts together.
    """
    folder = directory or REGISTRY.parent
    files = sorted({p for pattern in ("*train*.jsonl", "*dev*.json", "*dev*.jsonl",
                                      "history-probe-v1.json", "scenario-dev-v1.json")
                    for p in folder.glob(pattern)})
    if not files:
        raise ValueError("No open training/development assets found")
    normalize = re.compile(r"[^a-z0-9]+")
    questions = {normalize.sub(" ", q.lower()).strip() for _, _, turns in dialogues() for q, _ in turns}
    # Search all questions in one pass per record, including embedded serialized prompts.
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(q) for q in sorted(questions)) + r")\b")
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                match = pattern.search(normalize.sub(" ", line.lower()))
                if match:
                    raise ValueError(f"Existing question in {path.name}: {match.group(0)}")
    return dict(assets_scanned=len(files), distinct_questions=len(questions), exact_normalized_overlaps=0)
