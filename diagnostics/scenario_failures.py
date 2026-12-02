"""First automatically graded failures on the three saved closed-loop DEV trajectories."""

from collections import Counter, defaultdict
from itertools import combinations

from eval_tools.io import require
from training.scenario_dev import _passed
from .history_probe_errors import classify
from .scenario_coverage import missing_requirement


ARMS = ("parent", "weekly-full", "new")
GROUPS = ("early + covered", "early + missing", "late + covered", "late + missing")


def turn_record(row, observation, missing_functions=()):
    """Reduce a verified full replay before releasing its potentially large session."""
    require(row["case_id"] == observation["case_id"], "Wrong replayed scenario turn")
    critical = observation["critical_status"]
    error = observation["generation"].get("error")
    require(error in (None, "context_overflow"), "Infrastructure failure in scenario receipts")
    if critical == "review_required":
        status, reason = "review", observation["failure_category"]
    elif _passed(observation):
        status, reason = "pass", None
    else:
        status, reason = "failure", error or classify(observation)
    return {
        "case_id": row["case_id"], "dialogue_id": row["dialogue_id"],
        "turn_index": row["turn_index"], "primary": row["primary"], "design": row["design_family"],
        "status": status, "reason": reason, "critical_status": critical,
        "error_code": observation["after"]["exchanges"][-1].get("error_code"),
        "missing_function_call": missing_requirement(observation["expected_model_call_batches"], missing_functions),
        "prompt_sha256": observation["prompt_sha256"],
        "expected_refs": observation["expected_reference_alternatives"],
        "selected_refs": observation["selected_reference_targets"],
    }


def _dialogue(turns, metadata):
    turns = sorted(turns, key=lambda row: row["turn_index"])
    primary = [r for r in turns if r["primary"]]
    require([r["turn_index"] for r in turns] == list(range(1, len(turns) + 1)), "Incomplete scenario dialogue")
    require(len(primary) == 1 and primary[0]["turn_index"] == metadata["primary_turn"] and
            all(r["design"] == metadata["design"] for r in turns), "Inconsistent scenario design or primary turn")
    first = next((r for r in turns if r["status"] != "pass"), None)
    failure = next((r for r in turns if r["status"] == "failure"), None)
    later = turns[failure["turn_index"]:] if failure else []
    return {
        "primary": primary[0], "whole_pass": first is None,
        "first_nonpass": first, "first_failure": failure,
        "later_eligible": bool(later), "later_pass": any(r["status"] == "pass" for r in later),
    }


def _arm(records, coverage):
    dialogues = defaultdict(list)
    outside = Counter()
    all_statuses = Counter()
    case_ids = set()
    for r in records:
        require(r["case_id"] not in case_ids, "Duplicate scenario turn")
        case_ids.add(r["case_id"])
        all_statuses[r["critical_status"]] += 1
        if r["dialogue_id"] is None:
            require(r["design"] == "outside_scope" and not r["primary"], "Unexpected standalone scenario")
            outside[r["status"]] += 1
        else:
            dialogues[r["dialogue_id"]].append(r)
    require(dialogues.keys() == coverage.keys(), "Missing or unexpected scenario dialogue")
    episodes = {k: _dialogue(v, coverage[k]) for k, v in dialogues.items()}
    first_nonpass = Counter()
    reasons, codes, turns, missing_calls = Counter(), Counter(), Counter(), Counter()
    reviews_before_failure = later_eligible = later_pass = primary_pass = 0
    for ep in episodes.values():
        primary_pass += ep["primary"]["status"] == "pass"
        first, failure = ep["first_nonpass"], ep["first_failure"]
        first_nonpass[first["status"] if first else "pass"] += 1
        if failure is not None:
            reviews_before_failure += first["status"] == "review"
            later_eligible += ep["later_eligible"]
            later_pass += ep["later_pass"]
            turns[failure["turn_index"]] += 1
            reasons[failure["reason"]] += 1
            if failure["error_code"]:
                codes[failure["error_code"]] += 1
            missing_calls[failure["missing_function_call"]] += 1
    result = {
        "roots": len(episodes), "primary_pass": primary_pass, "whole_pass": first_nonpass["pass"],
        "outside": outside, "all_turn_critical_status": all_statuses,
        "first_nonpass": first_nonpass, "first_failure_reasons": reasons, "first_failure_error_codes": codes,
        "first_failure_positions": turns, "first_failure_missing_function": missing_calls,
        "prior_review_before_first_failure": reviews_before_failure,
        "only_reviews": first_nonpass["review"] - reviews_before_failure,
        "later_eligible": later_eligible, "later_pass": later_pass,
    }
    return episodes, result, case_ids


def _cohort(ids, episodes):
    primary = {name: {i for i in ids if arm[i]["primary"]["status"] == "pass"} for name, arm in episodes.items()}
    whole = {name: {i for i in ids if arm[i]["whole_pass"]} for name, arm in episodes.items()}
    pairs = {}
    for left, right in combinations(ARMS, 2):
        pairs[f"{right} minus {left}"] = {
            metric: {"gains": len(scores[right] - scores[left]), "losses": len(scores[left] - scores[right])}
            for metric, scores in (("primary", primary), ("whole", whole))
        }
    return {"roots": len(ids), "primary": {n: len(passed) for n, passed in primary.items()},
            "whole": {n: len(passed) for n, passed in whole.items()}, "paired": pairs,
            "first_failure_reasons": {
                name: Counter(arm[i]["first_failure"]["reason"] for i in ids if arm[i]["first_failure"])
                for name, arm in episodes.items()},
            "review_only": {
                name: sum(not arm[i]["first_failure"] and not arm[i]["whole_pass"] for i in ids)
                for name, arm in episodes.items()}}


def _groups(coverage):
    groups = {key: [] for key in GROUPS}
    families = defaultdict(list)
    for key, meta in coverage.items():
        depth = "late" if meta["deep_primary"] else "early"
        science = "missing" if meta["missing_anchor"] else "covered"
        groups[f"{depth} + {science}"].append(key)
        families[meta["design"]].append(key)
    return groups, families


def summarize(arms, coverage):
    """Use one root per dialogue; unresolved rows never receive an error attribution."""
    require(set(arms) == set(ARMS), "Expected all three scenario checkpoints")
    by_arm, models, reference_ids = {}, {}, None
    for name in ARMS:
        by_arm[name], models[name], ids = _arm(arms[name], coverage)
        require(reference_ids is None or ids == reference_ids, "Unpaired scenario turn membership")
        reference_ids = ids
    groups, families = _groups(coverage)
    flags = []
    for key in sorted(coverage):
        old, ep = by_arm["weekly-full"][key], by_arm["new"][key]
        old_target, target = old["primary"], ep["primary"]
        if target["critical_status"] == "detected" and old_target["critical_status"] != "detected":
            first = ep["first_failure"]
            flags.append({
                "case_id": target["case_id"], "design": target["design"], "reason": target["reason"],
                "first_failure_case": first["case_id"], "first_failure_reason": first["reason"],
                "first_nonpass": ep["first_nonpass"]["status"], "prior_primary_status": old_target["status"],
                "same_prompt": target["prompt_sha256"] == old_target["prompt_sha256"],
                "expected_refs": target["expected_refs"], "selected_refs": target["selected_refs"],
            })
    return {
        "models": models, "overall": _cohort(list(coverage), by_arm),
        "groups": {name: _cohort(ids, by_arm) for name, ids in groups.items()},
        "families": {name: _cohort(ids, by_arm) for name, ids in sorted(families.items())},
        "new_primary_flags": flags,
    }


def _counts(counter):
    return ", ".join(f"{key}={value}" for key, value in counter.most_common()) or "0"


def _group_line(name, group):
    primary = "/".join(str(group["primary"][n]) for n in ARMS)
    whole = "/".join(str(group["whole"][n]) for n in ARMS)
    pair = group["paired"]["new minus weekly-full"]
    changes = " ".join(f"+{pair[k]['gains']}/−{pair[k]['losses']}" for k in ("primary", "whole"))
    most_frequent = group["first_failure_reasons"]["new"].most_common(1)
    reason = f"{most_frequent[0][0]}={most_frequent[0][1]}" if most_frequent else "—"
    print(f"  {name:<26} {group['roots']:4}   {primary:<15} {whole:<15} {changes}   {reason}")


def print_summary(report, *, families=False):
    for name in ARMS:
        arm = report["models"][name]
        review, outside, first = arm["all_turn_critical_status"], arm["outside"], arm["first_nonpass"]
        print(f"{name}: целевой {arm['primary_pass']}/{arm['roots']}, целиком {arm['whole_pass']}/{arm['roots']}, "
              f"вне области {outside['pass']}/{outside.total()} (ошибка {outside['failure']}, спор {outside['review']}). "
              f"Все ходы: critical {review['detected']}, спор {review['review_required']}.")
        print(f"  Первый незачёт: ошибка {first['failure']}, спор {first['review']} "
              f"(затем ошибка {arm['prior_review_before_first_failure']}, только споры {arm['only_reviews']}).")
        print(f"  Целевой ход прошёл, диалог целиком не прошёл: {arm['primary_pass'] - arm['whole_pass']}.")
        print(f"  Первая автоматически установленная ошибка в диалоге: {_counts(arm['first_failure_reasons'])}.")
        print(f"  Ход первой ошибки: {_counts(arm['first_failure_positions'])}. "
              f"Позднее прошёл хотя бы один ход: {arm['later_pass']}/{arm['later_eligible']} с продолжением.")
        if name == "new":
            print(f"  Коды исполнения на первой ошибке: {_counts(arm['first_failure_error_codes'])}.")
            print(f"  Нужна ли на первой ошибке функция из якорей DEV, отсутствующих в новых сценариях TRAIN: "
                  f"{_counts(arm['first_failure_missing_function'])}.")
    print("Срезы: N | целевой parent/weekly-full/new | целиком parent/weekly-full/new | "
          "выигрыши/потери new к weekly-full по двум метрикам | частый тип первой ошибки new.")
    _group_line("все", report["overall"])
    for group, values in report["groups"].items():
        _group_line(group, values)
    if families:
        for family, values in report["families"].items():
            _group_line(family, values)
    print("early/late: целевой ход до 3-го включительно / позднее. "
          "missing: хотя бы одна исходная научная функция диалога отсутствовала в новой сценарной части TRAIN.")
    print(f"Новые автоматические critical на целевом ходу против weekly-full: {len(report['new_primary_flags'])}.")
    for f in report["new_primary_flags"]:
        match = "тот же" if f["same_prompt"] else "отличается"
        refs = f", ссылки {f['expected_refs']} → {f['selected_refs']}" if f["expected_refs"] != [[]] or f["selected_refs"] else ""
        print(f"  {f['case_id']} {f['reason']}{refs}, weekly-full={f['prior_primary_status']}, вход {match}; "
              f"первая ошибка {f['first_failure_case']} {f['first_failure_reason']}, первый незачёт {f['first_nonpass']}.")
    print("Поздний успешный ход может относиться к другому запросу. Причинность и спорные оценки требуют отдельной проверки.")
