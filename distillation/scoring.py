"""Compare complete answers, states and dialogues with the planned denominators."""

from collections import defaultdict

from eval_tools.io import require
from history import paired_bootstrap
from training import scenario_dev


def passed(observation):
    return bool(observation and observation["success"] is True
                and observation["critical_status"] == "none_observed")


def summarize(panel, observations):
    return scenario_dev.summarize_panel(panel, observations)


def _bound_rows(panel, observations):
    recorded = scenario_dev._scored(panel, observations)
    output = {}
    for row in panel.plan:
        value = recorded.get(row["case_id"])
        if value is None:
            continue
        for key in ("family_id", "bootstrap_family_id", "dialogue_id", "turn_index", "cohort", "panel"):
            require(key not in value or value[key] == row[key],
                    f"Changed frozen DEV metadata {key}: {row['case_id']}")
        output[row["case_id"]] = {**row, **value}
    return output


def _paired_rows(planned, left, right, *, root=False):
    gains, losses, both, critical, bounds = [], [], 0, [], [0, 0]
    designs = defaultdict(lambda: {"planned": 0, "gains": 0, "losses": 0})
    for row in planned:
        key = row["case_id"]
        a, b = left[key], right[key]
        before, after = passed(a), passed(b)
        change = int(after) - int(before)
        design = row["design_family"]
        designs[design]["planned"] += 1
        designs[design]["gains"] += int(change > 0)
        designs[design]["losses"] += int(change < 0)
        if change > 0:
            gains.append(key)
        elif change < 0:
            losses.append(key)
        both += before and after
        if b["critical_status"] == "detected" and a["critical_status"] != "detected":
            critical.append(key)
        bounds[0] += change - int(a["critical_status"] == "review_required")
        bounds[1] += change + int(b["critical_status"] == "review_required")
    require(planned, "An empty comparison cohort cannot produce an accuracy")
    result = {"planned": len(planned), "gains": len(gains), "losses": len(losses), "both_pass": both,
              "both_nonpass": len(planned) - both - len(gains) - len(losses),
              "delta": (len(gains) - len(losses)) / len(planned), "gain_cases": gains, "loss_cases": losses,
              "new_critical_cases": critical, "unresolved_net_bounds": bounds,
              "by_design_family": dict(sorted(designs.items()))}
    if root or all(row["cohort"] == "supported" and row["panel"] == "closed_loop" for row in planned):
        chosen = {row["case_id"] for row in planned}
        result["family_bootstrap_95"] = paired_bootstrap(
            {key: left[key] for key in chosen}, {key: right[key] for key in chosen}, seed=1729)
    return result


def paired(panel, left_rows, right_rows):
    """Keep automatic reviews in every denominator and require complete matched evidence."""
    left = _bound_rows(panel, left_rows)
    right = _bound_rows(panel, right_rows)
    planned_ids = {row["case_id"] for row in panel.plan}
    require(set(left) == set(right) == planned_ids, "A final paired comparison needs every planned observation")
    primary = [row for row in panel.plan if row["primary"]]
    outside = [row for row in panel.plan if row["cohort"] == "outside_scope"]
    groups = defaultdict(list)
    for row in panel.plan:
        if row.get("dialogue_id"):
            groups[row["dialogue_id"]].append(row)
    root_plan, root_left, root_right = [], {}, {}
    for root, turns in groups.items():
        template = turns[0]
        row = {**template, "case_id": root, "family_id": root}
        root_plan.append(row)
        for records, output in ((left, root_left), (right, root_right)):
            observations = [records[turn["case_id"]] for turn in turns]
            flags = {observation["critical_status"] for observation in observations}
            status = "detected" if "detected" in flags else "review_required" if "review_required" in flags else "none_observed"
            output[root] = {**row, "success": all(passed(observation) for observation in observations),
                            "critical_status": status}
    return {"primary": _paired_rows(primary, left, right),
            "whole_dialogues": _paired_rows(root_plan, root_left, root_right, root=True),
            "outside_scope": _paired_rows(outside, left, right),
            "planned_turns": len(panel.plan), "release_ready": False,
            "uncertainty_unit": "developer-authored dialogue design family",
            "root_independence_verified": False}
