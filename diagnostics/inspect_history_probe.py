"""Summarize paired nonpasses in the saved fresh history probe without inference."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

from history_prompt_abc import is_pass
from .history_probe_errors import LABELS, classify, evidence
from .history_probe_receipts import load_run
from .student_evidence import ROOT


ARMS = ("control", "indexed")
REVIEW = "review_required"


def summarize(context, aligned, expanded, *, list_cases=False):
    pairs = defaultdict(list)
    review_sets = defaultdict(list)
    errors = {arm: Counter() for arm in ARMS}
    shared_types = Counter()
    disputed_tasks = Counter()
    same_display_and_state = 0
    for row in context.plan:
        cid = row["case_id"]
        control, indexed = (aligned[arm][cid] for arm in ARMS)
        if is_pass(control) or is_pass(indexed):
            continue
        reviews = tuple(arm for arm in ARMS if aligned[arm][cid]["critical_status"] == REVIEW)
        review_sets[reviews].append(cid)
        if reviews:
            disputed_tasks[row["policy"]["kind"]] += 1
        if reviews == ARMS:
            same_display_and_state += int(
                control["delivered"]["assistant"] == indexed["delivered"]["assistant"]
                and control["after_semantic_sha256"] == indexed["after_semantic_sha256"]
            )

        labels = []
        for arm in ARMS:
            if arm in reviews:
                labels.append(None)
            else:
                label = classify(expanded[arm][cid])
                errors[arm][label] += 1
                labels.append(label)
        if labels[0] is not None and labels[0] == labels[1]:
            shared_types[labels[0]] += 1
        pairs[tuple(labels)].append(cid)

    common = sum(map(len, pairs.values()))
    resolved = len(review_sets[()])
    same = sum(shared_types.values())
    lines = [
        f"Общий незачёт по автоматической проверке ответа и состояния — {common} из {len(context.plan)} сценариев.",
        f"Обе оценки определены — {resolved}. Один тип ошибки у обеих веток — {same}, "
        f"разные типы — {resolved - same}.",
        "",
        "Тип ошибки                                 control  indexed  у обеих",
    ]
    totals = errors["control"] + errors["indexed"]
    for label in sorted(totals, key=lambda key: (-totals[key], key)):
        a, b = (errors[arm][label] for arm in ARMS)
        lines.append(f"{LABELS[label]:<42} {a:>6}  {b:>7}  {shared_types[label]:>7}")
    lines.append(f"{'Всего определённых оценок':<42} "
                 f"{errors['control'].total():>6}  {errors['indexed'].total():>7}  {same:>7}")
    lines.append("В смешанной паре в таблицу входит только определённая оценка.")

    lines.extend(["", f"Спорная оценка хотя бы у одной ветки — {common - resolved} из {common}."])
    for group, title in ((("control",), "Только control"), (("indexed",), "Только indexed"), (ARMS, "Обе ветки")):
        ids = review_sets[group]
        example = f" (например, {ids[0]})" if ids else ""
        lines.append(f"  {title} — {len(ids)}{example}")
    if review_sets[ARMS]:
        lines.append(f"  У обеих спорно и совпали показанный текст и состояние — {same_display_and_state}.")
    if disputed_tasks:
        common_tasks = ", ".join(f"{task} ({n})" for task, n in disputed_tasks.most_common(3))
        lines.append(f"  Самые частые задания среди спорных — {common_tasks}.")
    full_reviews = [sum(obs["critical_status"] == REVIEW for obs in aligned[arm].values()) for arm in ARMS]
    lines.append(f"На всей панели спорных оценок: control {full_reviews[0]}, indexed {full_reviews[1]}.")
    if resolved:
        lines.extend(["", "Частые сочетания определённых оценок (control / indexed), по одному примеру:"])
        determined = [(labels, ids) for labels, ids in pairs.items() if None not in labels]
        for (a, b), ids in sorted(determined, key=lambda pair: (-len(pair[1]), pair[0]))[:3]:
            cid = ids[0]
            lines.append(f"  {len(ids)} × {LABELS[a]} / {LABELS[b]} — {cid}")
            first, second = (evidence(expanded[arm][cid]) for arm in ARMS)
            lines.append(f"    Обе ветки: {first}" if first == second else f"    control: {first}\n    indexed: {second}")

    if list_cases:
        for disputed, title in ((False, "Сценарии с двумя определёнными оценками"),
                                (True, "Сценарии, требующие разбора")):
            lines.extend(["", f"{title} (control / indexed)"])
            for (a, b), ids in pairs.items():
                if (a is None or b is None) == disputed:
                    lines.append(f"  {LABELS.get(a, 'спорно')} / {LABELS.get(b, 'спорно')} — {', '.join(ids)}")
    return "\n".join(lines)


def inspect(root=ROOT, *, list_cases=False):
    context, aligned, expanded = load_run(Path(root).resolve(strict=True))
    return summarize(context, aligned, expanded, list_cases=list_cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true", help="Also list each common nonpass by ID")
    args = parser.parse_args()
    try:
        print(inspect(list_cases=args.cases))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        sys.exit(f"History probe report: {error}")
