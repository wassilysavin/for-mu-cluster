"""Classify verified nonpasses by evaluator verdict, runtime error or frozen program difference."""

import json

from .inspect_history_prompt_abc import saved_calls
from .inspect_qwen_failures import align_calls, compare_calls, json_key
from .student_errors import REFERENCE_KEYS


LABELS = {
    "history_integrity": "Нарушена целостность истории",
    "wrong_reference": "Выбрана неверная ссылка",
    "omitted_reference": "Пропущена обязательная ссылка",
    "invalid_reference": "Указана недоступная ссылка",
    "unnecessary_clarification": "Лишний уточняющий вопрос",
    "incomplete_output": "Незавершённая генерация",
    "malformed_output": "Неразбираемый формат вызова",
    "unknown_function": "Функция недоступна в этом контексте",
    "contract_not_implemented": "Нет реализации для этих аргументов",
    "conflicting_actions": "Взаимоисключающие действия",
    "wrong_history_operation": "Другое действие в диалоге",
    "wrong_function": "Другая предметная функция",
    "missing_call": "Пропущен вызов",
    "extra_call": "Лишний вызов",
    "call_order": "Изменён порядок вызовов",
    "reference_arguments": "Расхождение в аргументах ссылки",
    "wrong_subject": "Расхождение в предмете запроса",
    "condition_arguments": "Расхождение в условиях или литералах",
    "other_arguments": "Прочие расхождения в аргументах",
    "mixed_program_differences": "Несколько типов расхождений",
    "ambiguous_program_alignment": "Неоднозначное сравнение с эталонами",
    "execution_error": "Иная ошибка исполнения",
}

HISTORY_OPERATIONS = {"repeat_answer", "repeat_exchange", "retry_exchange", "cancel_pending",
                      "clarify_reference", "decline_request"}
CONDITION_FIELDS = {
    "already_exists", "available_gpu_count", "condition_subject", "condition_value", "correct",
    "data_format", "editable", "gpu_available", "gpu_out_of_memory", "individualize", "literal",
    "literals", "operator", "overwrite", "preprocessing", "present", "refinement_on_gpu",
    "run_labels_present", "satisfied", "slice_time_corrected", "tr_positive", "value_state",
}


def _operation(call):
    name = call["name"]
    if name in HISTORY_OPERATIONS:
        return name
    if name.startswith("change_"):
        return ("_replace",)
    return tuple(k for k in ("_replace", "_supersede", "_resolve", "_clarify") if k in call["arguments"]) or "fresh"


def _difference_type(diff):
    kind = diff["kind"]
    if kind == "wrong_function":
        actual, expected = _operation(diff["actual"]), _operation(diff["expected"])
        return "wrong_function" if actual == expected else "wrong_history_operation"
    if kind in {"missing_call", "extra_call", "call_order"}:
        return kind
    field = diff["path"].removeprefix("arguments.").removeprefix("changes.").split("[")[0]
    if field in REFERENCE_KEYS:
        return "reference_arguments"
    if field in {"_clarify", "_missing", "_each"}:
        return "wrong_history_operation"
    if field in {"subject", "requested_subjects", "component", "default_group"}:
        return "wrong_subject"
    if field in CONDITION_FIELDS or field.endswith(("_enabled", "_held_fixed")):
        return "condition_arguments"
    return "other_arguments"


def _program_type(actual, allowed):
    alignments = [align_calls(actual, expected) for expected in allowed]
    cost = min(a["cost"] for a in alignments)
    if not cost:
        return "execution_error"
    labels = set()
    for alignment in alignments:
        if alignment["cost"] != cost:
            continue
        if alignment["alignment_ambiguous"]:
            return "ambiguous_program_alignment"
        kinds = {_difference_type(d) for d in alignment["differences"]}
        labels.add(kinds.pop() if len(kinds) == 1 else "mixed_program_differences")
    return labels.pop() if len(labels) == 1 else "ambiguous_program_alignment"


def classify(observation):
    """Return one descriptive label for a replayed, automatically resolved nonpass."""
    status = observation["critical_status"]
    if status == "review_required" or observation["success"]:
        raise ValueError("Expected a nonpassing observation without unresolved review")
    if status == "detected":
        return observation["critical_category"]
    if observation["failure_category"] == "unnecessary_clarification":
        return "unnecessary_clarification"
    exchange = observation["after"]["exchanges"][-1]
    code = exchange.get("error_code")
    if observation["generation"].get("error"):
        raise ValueError("A provider failure is not a model error type")
    if not observation["generation"]["complete"] or code == "incomplete_model_output":
        return "incomplete_output"
    if code == "unknown_reference":
        return "invalid_reference"
    if code in {"unknown_function", "contract_not_implemented", "conflicting_actions"}:
        return code
    calls = saved_calls(observation)
    if calls is None:
        return "malformed_output"
    if code != "invalid_arguments":
        return "execution_error"
    return _program_type(calls, observation["expected_model_call_batches"])


def _brief(value, limit=42):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit - 1] + "…"


def evidence(observation):
    """Quote bounded expected and observed details for one already replayed automatic verdict."""
    label = classify(observation)
    generation = observation["generation"]
    code = observation["after"]["exchanges"][-1].get("error_code")
    if label in {"wrong_reference", "omitted_reference"}:
        allowed = observation["expected_reference_alternatives"]
        selected = observation["selected_reference_targets"]
        return f"допустимые ссылки {_brief(allowed)}, выбраны {_brief(selected)}"
    if label == "incomplete_output":
        return f"остановка {_brief(generation.get('finish_reason'))}, код {_brief(code)}"
    if label in {"malformed_output", "execution_error", "history_integrity"}:
        return f"код {_brief(code or observation.get('critical_category'))}"

    actual = saved_calls(observation)
    names = [call["name"] for call in actual] if actual else []
    if label in {"contract_not_implemented", "unknown_function", "invalid_reference", "conflicting_actions"}:
        return f"код {_brief(code)}, вызовы {_brief(names)}"
    nearest = compare_calls(actual, observation["expected_model_call_batches"])
    if nearest["alignment_ambiguous"]:
        return f"сопоставление неоднозначно, вызовы {_brief(names)}"
    if not nearest["differences"]:
        return f"вызовы {_brief(names)}"
    diff = nearest["differences"][0]
    kind = diff["kind"]
    if "path" in diff:
        left = _brief(diff["expected"]) if "expected" in diff else "∅"
        right = _brief(diff["actual"]) if "actual" in diff else "∅"
        return f"{_brief(diff['path'])}: ожид. {left}, получено {right}"
    if kind == "call_order":
        for i, (expected, received) in enumerate(zip(nearest["expected"], actual), 1):
            if json_key(expected) != json_key(received):
                return f"позиция {i}: ожид. {_brief(expected, 55)}, получено {_brief(received, 55)}"
    left = _brief(diff["expected"]["name"]) if "expected" in diff else "∅"
    right = _brief(diff["actual"]["name"]) if "actual" in diff else "∅"
    return f"вызов: ожид. {left}, получено {right}"
