"""Summarize teacher and student decisions on the same saved student histories."""

from collections import Counter, defaultdict

from history import paired_bootstrap
from diagnostics.inspect_qwen_failures import compare_calls
from diagnostics.student_errors import REFERENCE_KEYS
from eval_tools.io import digest, require


MODELS = ("new", "qwen")
STATUSES = ("pass", "failure", "review")


def _structural_signals(calls, allowed_batches):
    if not calls:
        return {"program_unavailable"}
    comparison = compare_calls(calls, allowed_batches)
    if comparison["alignment_ambiguous"]:
        return {"ambiguous_alignment"}
    signals = set()
    for diff in comparison["differences"]:
        kind = diff["kind"]
        if kind == "wrong_function":
            signals.add("function")
        elif kind in ("missing_call", "extra_call", "call_order"):
            signals.add(kind)
        else:
            path = diff["path"].removeprefix("arguments.").split("[", 1)[0].split(".", 1)[0]
            signals.add("history_address" if path in REFERENCE_KEYS else "arguments")
    return signals


def _transport_failure(generation, transport_error, error_code):
    if generation.get("error") == "context_overflow" or transport_error == "context_overflow":
        return "context_overflow"
    if transport_error == "invalid_qwen_output" or error_code == "invalid_model_output":
        return "invalid_format"
    if generation.get("complete") is False and generation.get("finish_reason") == "length":
        return "output_token_limit"
    if transport_error == "incomplete_qwen_output" or error_code == "incomplete_model_output":
        return "incomplete_output"
    require(transport_error is None, "Unknown model transport failure")
    return None


def compact_outcome(score, *, calls, allowed_batches, error_code=None, transport_error=None):
    """Keep evaluator verdicts separate from descriptive call-program discrepancies."""
    critical = score["critical_status"]
    require(type(score["success"]) is bool and critical in ("none_observed", "detected", "review_required"),
            "Invalid evaluator status")
    require(not score["success"] or critical == "none_observed", "Inconsistent successful evaluator verdict")
    status = "pass" if score["success"] else "failure"
    if critical == "review_required":
        status = "review"
    category = score.get("critical_category")
    generation = score.get("generation", {})
    outcome = {"status": status, "critical_status": critical, "failure_category": score.get("failure_category"),
               "critical_category": category, "error_code": error_code, "signals": [],
               "decoded_calls_sha256": digest(calls) if calls else None,
               "finish_reason": generation.get("finish_reason"),
               "transport_failure": _transport_failure(generation, transport_error, error_code)}
    if status != "failure":
        return outcome

    signals = _structural_signals(calls, allowed_batches)
    if category in ("omitted_reference", "wrong_reference") or error_code == "unknown_reference":
        signals.add("history_address")
    if error_code == "unknown_function":
        signals.add("function")
    outcome["signals"] = sorted(signals)
    return outcome


def _counts(pairs):
    matrix = {left: dict.fromkeys(STATUSES, 0) for left in STATUSES}
    models = {}
    for model in MODELS:
        outcomes = [p[model] for p in pairs]
        models[model] = {
            "passed": sum(o["status"] == "pass" for o in outcomes),
            "critical_detected": sum(o["critical_status"] == "detected" for o in outcomes),
            "unresolved": sum(o["status"] == "review" for o in outcomes),
            "failure_signals": dict(Counter(s for o in outcomes for s in o["signals"])),
            "execution_codes": dict(Counter(o["error_code"] for o in outcomes if o["error_code"])),
            "transport_failures": dict(Counter(o["transport_failure"] for o in outcomes if o["transport_failure"])),
            "generation_stops": dict(Counter(o["finish_reason"] for o in outcomes if o["finish_reason"])),
        }
    fixed_signals, introduced_signals = Counter(), Counter()
    common_signals = dict.fromkeys(("function", "arguments", "history_address"), 0)
    same_failed_programs = 0
    new_flags = 0
    for row in pairs:
        new, qwen = row["new"], row["qwen"]
        left, right = new["status"], qwen["status"]
        matrix[left][right] += 1
        if left == "failure" and right == "pass":
            fixed_signals.update(new["signals"])
        if left == "pass" and right == "failure":
            introduced_signals.update(qwen["signals"])
        if left == right == "failure":
            student_hash = new["decoded_calls_sha256"]
            same_failed_programs += student_hash is not None and student_hash == qwen["decoded_calls_sha256"]
            for signal in common_signals:
                common_signals[signal] += signal in new["signals"] and signal in qwen["signals"]
        new_flags += qwen["critical_status"] == "detected" and new["critical_status"] != "detected"
    both = matrix["pass"]["pass"]
    gains = models["qwen"]["passed"] - both
    losses = models["new"]["passed"] - both
    return {
        "planned": len(pairs), "models": models, "new_by_qwen_status": matrix,
        "both_pass": both, "gains": gains, "losses": losses, "both_nonpass": len(pairs) - both - gains - losses,
        "auto_fail_to_pass": matrix["failure"]["pass"], "pass_to_auto_fail": matrix["pass"]["failure"],
        "both_auto_fail": matrix["failure"]["failure"], "same_failed_programs": same_failed_programs,
        "common_failure_signals": common_signals,
        "fixed_failure_signals": dict(fixed_signals), "introduced_failure_signals": dict(introduced_signals),
        "new_qwen_critical_flags": new_flags,
    }


def _primary_comparison(plan, pairs):
    scores = {model: {} for model in MODELS}
    by_design, roots = {}, set()
    for key, meta in plan.items():
        if not meta["primary"]:
            continue
        design = meta["design_family"]
        root = meta["dialogue_id"]
        require(root and root not in roots and meta["cohort"] == "supported" and meta["panel"] == "closed_loop"
                and meta["bootstrap_family_id"] == design, "Invalid designated primary turn or design family")
        roots.add(root)
        for model in MODELS:
            outcome = pairs[key][model]
            scores[model][key] = {"family_id": root, "cohort": meta["cohort"], "panel": meta["panel"],
                                  "bootstrap_family_id": design, "success": outcome["status"] == "pass",
                                  "critical_status": outcome["critical_status"]}
        diff = int(scores["qwen"][key]["success"]) - int(scores["new"][key]["success"])
        group = by_design.setdefault(design, {"n": 0, "gains": 0, "losses": 0})
        group["n"] += 1
        group["gains"] += int(diff > 0)
        group["losses"] += int(diff < 0)
    require(roots, "No designated primary turns for paired uncertainty")
    net = sum(group["gains"] - group["losses"] for group in by_design.values())
    return {"delta": net / len(roots), "by_design_family": by_design,
            "family_bootstrap_95": paired_bootstrap(scores["new"], scores["qwen"], seed=1729)}


def summarize(plan, rows):
    """Require one pair for every planned decision, independent of observation order."""
    planned = {}
    for row in plan:
        key = row["case_id"]
        require(key not in planned and row["cohort"] in ("supported", "outside_scope"),
                "Duplicate or invalid planned teacher comparison case")
        planned[key] = row
    require(planned, "Empty teacher comparison plan")
    by_id = {}
    for row in rows:
        key = row["case_id"]
        require(key in planned and key not in by_id, "Unplanned or duplicate paired case")
        by_id[key] = row
    require(len(by_id) == len(planned), "Incomplete teacher comparison")
    groups, designs = defaultdict(list), defaultdict(list)
    for key, meta in planned.items():
        pair = by_id[key]
        groups[meta["cohort"]].append(pair)
        if meta["primary"]:
            groups["primary"].append(pair)
        designs[meta["design_family"]].append(pair)
    return {
        "all_turns": _counts(list(by_id.values())),
        "cohorts": {name: _counts(groups[name]) for name in ("supported", "primary", "outside_scope")},
        "by_design": {name: _counts(pairs) for name, pairs in sorted(designs.items())},
        "primary_family_comparison": _primary_comparison(planned, by_id),
        "history_source": "fixed_new_before_turn", "release_ready": False,
    }


def _signals(counts):
    return ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "0"


def print_summary(report):
    all_turns = report["all_turns"]
    print("Fixed-history DEV, one decision per saved new prompt.")
    for name, group in (("all", all_turns), *report["cohorts"].items()):
        models = group["models"]
        print(f"{name}: new {models['new']['passed']}/{group['planned']}, "
              f"Qwen {models['qwen']['passed']}/{group['planned']}, "
              f"Qwen-only passes {group['gains']}, new-only passes {group['losses']}.")
    primary = report["primary_family_comparison"]
    interval = primary["family_bootstrap_95"]
    print(f"Primary Qwen minus new: {100 * primary['delta']:+.1f} pp, paired 95% interval "
          f"[{100 * interval['lower']:+.1f}, {100 * interval['upper']:+.1f}] pp across {interval['families']} "
          "authored design families; pending reviews counted as nonpasses.")
    print("Primary gains/losses by design: " + ", ".join(f"{design} {g['gains']}/{g['losses']}"
          for design, g in sorted(primary["by_design_family"].items())) + ".")
    print(f"Both pass {all_turns['both_pass']}, both nonpass {all_turns['both_nonpass']}.")
    print(f"Both automatically failed {all_turns['both_auto_fail']}, identical decoded calls "
          f"{all_turns['same_failed_programs']}, shared signals {_signals(all_turns['common_failure_signals'])}.")
    for model in MODELS:
        totals = all_turns["models"][model]
        print(f"{model}: automatic critical {totals['critical_detected']}, unresolved {totals['unresolved']}, "
              f"transport failures {_signals(totals['transport_failures'])}, "
              f"generation stops {_signals(totals['generation_stops'])}.")
    print(f"New Qwen automatic critical flags: {all_turns['new_qwen_critical_flags']}.")
    print(f"Student automatic failures corrected: {all_turns['auto_fail_to_pass']}, overlapping signals "
          f"{_signals(all_turns['fixed_failure_signals'])}.")
    print(f"Student passes turned into Qwen automatic failures: {all_turns['pass_to_auto_fail']}, "
          f"overlapping signals {_signals(all_turns['introduced_failure_signals'])}.")
