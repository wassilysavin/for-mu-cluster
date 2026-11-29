"""Read and verify the frozen scenario roots for the fresh history prompt comparison."""

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from data_tools.transfer_split import normalize
from eval_tools.io import digest, registry_at, require
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from history_prompt_abc import N_TOOLS, fixed_input
from history_prompt_formats import render


FILES = {
    "probe": ("assets/history-probe-v1.json", "58c47b151cb1c28bfb51a9f86a2b9c9ccba786f9dcd11d226c564c2b0c6a3352"),
}


def load_panel(paths):
    registry, source = registry_at(paths["registry"])
    raw = Path(paths["probe"]).read_bytes()
    require(digest(raw) == FILES["probe"][1], "Changed frozen scenario file")
    cases = json.loads(raw)
    require(cases["schema"] == "history-probe-v1"
            and set(cases["blocks"]) == set("abcdef"), "Unexpected scenario design")
    plan = []
    harness = createActualHistoryHarness(api())
    for block, rows in cases["blocks"].items():
        require(len(rows) == 32, f"Expected 32 different roots in block {block}")
        for case in rows:
            cid = case["id"]
            require(case["prefix"] and case["scenario"].strip() and case["question"].strip(),
                    f"Missing history, scenario or target question in {cid}")
            row = {
                "case_id": cid, "family_id": cid, "bootstrap_family_id": cid,
                "panel": "fixed_prefix", "cohort": "supported", "split": "dev",
                "turn_index": 0, "dialogue_id": None, "initial_prefix": case["prefix"],
                "question": case["question"], "policy": case["policy"], "design_block": block,
            }
            before = harness.initial(registry, row)
            row["reference_eligible"] = bool(harness.resolve(row, before)["reference_targets"])
            plan.append(row)
    for label, values in (
        ("case identifier", [row["case_id"] for row in plan]),
        ("target question", [normalize(row["question"]) for row in plan]),
        ("history", [tuple(normalize(e["question"]) for e in row["initial_prefix"]) for row in plan]),
        ("prefix program and target policy", [
            digest([[e.get("calls", e.get("raw_output")) for e in row["initial_prefix"]], row["policy"]])
            for row in plan
        ]),
    ):
        require(len(set(values)) == len(plan), f"Repeated {label} in fresh panel")
    fingerprint = digest({"source": digest(raw), "registry": source["fingerprint"], "plan": plan})
    return SimpleNamespace(registry=registry, plan=plan, bundleHash=fingerprint)


def check_panel(context, tokenizer_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.no_truncation()
    tok.no_padding()
    core = api()
    harness = createActualHistoryHarness(core)
    names = {tool["name"] for tool in context.registry.tools}
    require(len(names) == N_TOOLS, "Domain registry differs from the original prompt experiment")
    policies = Counter()
    tokens = []
    programs = 0
    for row in context.plan:
        cid = row["case_id"]
        before, target = fixed_input(context, harness, row)
        tools = core.modelTools(context.registry, before["semantic"], before["exchanges"])
        require(names <= {tool["name"] for tool in tools}, f"Missing domain functions at {cid}")
        for batch in target["allowed_batches"]:
            encoded = core.encodeCalls(batch)
            require(core.decodeCalls(encoded) == batch, f"Native program round trip differs at {cid}")
            after = core.applyModelOutput(context.registry, before, target["question"], encoded)
            score = harness.grade(context.registry, row, before, after, target)
            require(score["success"] and score["critical_status"] == "none_observed", f"Invalid target at {cid}")
            programs += 1
        prompts = [render(context.registry, core, before, target["question"], arm)
                   for arm in ("control", "indexed")]
        require(prompts[0] != prompts[1], f"Identical control and indexed inputs at {cid}")
        for prompt in prompts:
            require(cid not in prompt, f"An authored case identifier is visible at {cid}")
            length = len(tok.encode(prompt, add_special_tokens=False).ids)
            require(length + 512 <= 32768, f"Input leaves insufficient output space at {cid}")
            tokens.append(length)
        policies[row["policy"]["kind"]] += 1
    print(f"Verified {len(context.plan)} scenario roots, {programs} allowed programs and {len(names)} tools. "
          f"Prompt length {min(tokens)}–{max(tokens)} tokens. Policies {dict(sorted(policies.items()))}.", flush=True)
