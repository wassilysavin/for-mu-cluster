"""Render the fixed-prefix history diagnostic without changing native prompts."""

from evaluation.explicit_history import explicit_history
from evaluation.history_train import renderPrompt
from evaluation.schema import js_json


ARMS = ("control", "flat", "indexed", "instruction")
USER_TURN = "<end_of_turn>\n<start_of_turn>user\n"
TABLE_INSTRUCTION = (
    "If provided, the index describes the actual history below. Exchange IDs identify displayed replies, including errors. "
    "Answer IDs identify scientific subanswers. Use the recorded relationships to distinguish an original "
    "answer, its revision, and a quotation. Only active_pending lists current clarification targets. "
    "Choose a reference from the actual records based on the user's request. "
    "Follow the existing function contract and keep every requested obligation."
)
COMMON = (
    "The same recorded facts may be written as a JSON object or as ordered lines. "
    "Read the recorded exchange, its ordered displayed parts, active pending items and current focus. "
    "Each displayed part belongs to the recorded exchange immediately before it."
)
INTRO = f"\n\n{TABLE_INSTRUCTION}\n{COMMON}\nActual history data:\n"


def _json(value):
    return js_json(value).replace("<", r"\u003c")


def _flat(index):
    lines = []
    for exchange in index["exchanges"]:
        reply = {key: value for key, value in exchange.items() if key != "parts"}
        lines.append("Reply " + _json(reply))
        lines.extend("Displayed part " + _json(part) for part in exchange["parts"])
    lines.extend("Pending " + _json(item) for item in index["active_pending"])
    lines.append("Focus " + _json(index["focus"]))
    return "\n".join(lines)


def render(registry, core, before, question, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown prompt arm: {arm}")

    prompt = renderPrompt(registry, core, before, question)
    if arm == "control" or not before["exchanges"]:
        return prompt

    prefix, separator, user = prompt.partition(USER_TURN)
    if not separator or USER_TURN in user:
        raise ValueError("Unexpected native user-turn boundary")

    data = ""
    if arm != "instruction":
        index = explicit_history(before)
        data = _flat(index) if arm == "flat" else _json(index)
    return f"{prefix}{INTRO}{data}{separator}{user}"
