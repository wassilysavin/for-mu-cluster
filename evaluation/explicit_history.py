"""Project actual conversation state into a compact reference index."""

from .schema import freeze


def _reference_part(part, answers):
    kind = part["kind"]
    if kind == "answer":
        answer = answers[part["id"]]
        call = answer["call"]
        links = {key: answer[key] for key in ("revises", "resolves", "repeats") if key in answer}
        return dict(kind=kind, answer_id=answer["id"], function=call["name"], arguments=call["arguments"], **links)
    if kind in ("clarification", "cancellation"):
        return dict(kind=kind, pending_id=part["id"])
    if kind == "replayed_exchange":
        return dict(kind=kind, exchange_id=part["id"])
    return dict(kind=kind)


def explicit_history(session):
    """Index visible exchange parts and current pending requests without copying display text."""
    semantic = session["semantic"]
    turns = {turn["id"]: turn for turn in semantic["turns"]}
    exchanges, pending_origins = [], {}
    for exchange in session["exchanges"]:
        row = dict(id=exchange["id"], outcome=exchange["outcome"], parts=[])
        if "error_code" in exchange:
            row["error_code"] = exchange["error_code"]
        if "semantic_turn_id" in exchange:
            turn = turns[exchange["semantic_turn_id"]]
            row["turn_id"] = turn["id"]
            answers = {answer["id"]: answer for answer in turn["answers"]}
            row["parts"] = [_reference_part(part, answers) for part in turn["response_parts"]]
            for part in row["parts"]:
                if part["kind"] == "clarification":
                    pending_origins[part["pending_id"]] = exchange["id"]
            retries = [effect["target"] for effect in turn["effects"] if effect["kind"] == "exchange_retried"]
            if retries:
                row["retried_exchange_id"] = retries[0]
        exchanges.append(row)
    return freeze(
        dict(
            exchanges=exchanges,
            active_pending=[dict(item, exchange_id=pending_origins[item["id"]]) for item in semantic["pending"]],
            focus=semantic["focus"],
        )
    )
