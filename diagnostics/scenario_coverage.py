"""Describe coverage of the open scenario DEV by the new scenario TRAIN component."""

import json

from eval_tools.io import digest, require
from training import scenario_dev, scenario_roots, scenario_train


def describe(panel):
    """Return one coverage record per supported dialogue, keyed by its actual plan ID."""
    roots = scenario_train.load_roots()
    max_train_turn = max(len(root["turns"]) for root in roots)
    source_ids = {source for root in roots for source in root["source_case_ids"]}
    inventory, _ = scenario_roots.inventory()
    anchors = {atom["id"]: atom["call"]["name"] for atom in inventory if atom["id"] in source_ids}
    require(anchors.keys() == source_ids, "Missing scientific source anchor in scenario TRAIN")
    trained = set(anchors.values())

    raw = scenario_dev.ASSET.read_bytes()
    require(digest(raw) == scenario_dev.ASSET_SHA256, "Unexpected scenario DEV specification")
    manifest = json.loads(raw)
    by_pair = {}
    for spec in manifest["scenarios"]:
        a, b = [manifest["atoms"][index]["call"] for index in spec["atoms"]]
        pair = scenario_dev.pair_key(a, b)
        require(pair not in by_pair, "Repeated DEV anchor pair")
        by_pair[pair] = spec["design"], frozenset({a["name"], b["name"]} - trained)

    descriptions = {}
    for row in panel.plan:
        if not row["primary"]:
            continue
        root, pair = row["dialogue_id"], row["pair_key"]
        require(root and root not in descriptions and pair in by_pair, "Unbound DEV primary or anchor pair")
        design, missing = by_pair.pop(pair)
        require(design == row["design_family"], "Unexpected DEV design for anchor pair")
        descriptions[root] = {
            "design": design,
            "primary_turn": row["turn_index"],
            "deep_primary": row["turn_index"] > max_train_turn,
            "missing_anchor": bool(missing),
            "missing_functions": missing,
        }
    require(not by_pair, "Scenario DEV plan omits primary cases")
    return descriptions


def missing_requirement(allowed_batches, missing_functions):
    """Does every valid program require a direct or revision call to an absent anchor?"""
    require(bool(allowed_batches) and all(allowed_batches), "Missing allowed program for coverage attribution")
    names = set(missing_functions)
    names.update({"change_" + name for name in names})
    needed = [any(call["name"] in names for call in batch) for batch in allowed_batches]
    if all(needed):
        return "required"
    return "optional" if any(needed) else "none"
