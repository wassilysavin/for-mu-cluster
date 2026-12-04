"""Verify the exact controller update permitted to resume the five-hour release."""

from eval_tools.io import digest, require
from source_provenance import archived_record


ORIGINAL = "80a8fb507c3d88f62e3c07ca3f0413ae3ded826a"
ORIGINAL_FILES_SHA256 = "6a5ea356573b4aa8745279ca795582604c7f66cbd6a1d0eb70c1ed630462c3cd"
CONTROLLERS = {
    "plan_choice_expanded.py": "d09f13cd53981b4b69b451377d5f34a4f8ae288a4ad28a53e4be590bb3fb7697",
    "diagnostics/plan_choice_budget.py": "f160d18fa1769fca63e1ce28607f244bc853566060e249260332e7b49905f9b9",
}
COMPAT_FILE = "diagnostics/plan_choice_budget_compat.py"


def check_legacy_protocol(root, saved, current):
    revised = {}
    original_files = []
    for record in current["files"]:
        name = record["path"]
        if name in CONTROLLERS:
            require(record["sha256"] == CONTROLLERS[name], "Unrecognized budget controller revision")
            revised[name] = record
            original_files.append(archived_record(root, ORIGINAL, name))
        elif name == COMPAT_FILE:
            revised[name] = record
        else:
            original_files.append(record)
    require(revised.keys() == set(CONTROLLERS) | {COMPAT_FILE}
            and digest(original_files) == ORIGINAL_FILES_SHA256
            and 0 < current["time_budget"]["hours"] <= 5
            and saved == {**current, "files": original_files}, "Experiment inputs or implementation changed")
    return [revised[name] for name in sorted(revised)]
