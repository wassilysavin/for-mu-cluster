"""Pair whole own-history episodes and separately audit native program coverage per turn."""

from eval_tools.io import require
from evaluation.schema import canonical


def passed(row):
    return row["success"] and row["critical_status"] == "none_observed"


def program_ranks(row):
    options = row["selection"]
    gold = {canonical(batch) for batch in row["allowed_batches"]}
    available = any(canonical(batch) in gold for batch in options["proposed"])
    ranking = sorted(range(len(options["ranked"])), key=lambda i: -options["scores"][i])
    # Ties are settled by token path in the scorer; always use its actual winner at rank 1.
    if options["winner"] is not None:
        ranking.remove(options["winner"])
        ranking.insert(0, options["winner"])
    rank = next((pos for pos, index in enumerate(ranking, 1)
                 if canonical(options["ranked"][index]) in gold), None)
    return available, rank


def summarize(results, episode_ids, panel_hash):
    arms = {}
    observations = {}
    whole = {}
    for arm, episodes in results.items():
        require(len(episodes) == len(episode_ids), f"Incomplete {arm} dialogue count")
        rows = []
        whole[arm] = {}
        for expected, episode in zip(episode_ids, episodes, strict=True):
            turns = episode["rows"]
            require(episode["panel_sha256"] == panel_hash and turns and
                    all(t["dialogue_id"] == expected for t in turns) and
                    [t["turn_index"] for t in turns] == list(range(1, len(turns) + 1)),
                    f"Unexpected panel or turns for {arm}/{expected}")
            whole[arm][expected] = all(map(passed, turns))
            rows.extend(turns)
        observations[arm] = {r["case_id"]: r for r in rows}
        require(len(observations[arm]) == len(rows), f"Duplicate turn in {arm}")
        active = [r for r in rows if r["cohort"] == "supported"]
        counts = {"dialogues": len(episodes), "whole_pass": sum(whole[arm].values()),
                  "turns": len(rows), "turn_pass": sum(map(passed, rows)),
                  "supported_turns": len(active), "supported_pass": sum(map(passed, active)),
                  "critical_flags": sum(r["critical_status"] == "detected" for r in rows),
                  "unresolved": sum(r["critical_status"] == "review_required" for r in rows)}
        if arm != "A":
            ranks = [program_ranks(r) for r in rows]
            counts.update(exact_gold_proposed=sum(a for a, _ in ranks),
                          exact_gold_scored=sum(rank is not None for _, rank in ranks),
                          exact_gold_selected=sum(rank == 1 for _, rank in ranks),
                          greedy_fallback=sum(r["selection"]["winner"] is None for r in rows))
        arms[arm] = counts
    def compare(control, arm):
        baseline, candidate = observations[control], observations[arm]
        require(baseline.keys() == candidate.keys(), "Arms have different planned turns")
        shared = [k for k in baseline if baseline[k]["prompt_sha256"] == candidate[k]["prompt_sha256"]]
        return {"whole_gains": [d for d in episode_ids if whole[arm][d] and not whole[control][d]],
                "whole_losses": [d for d in episode_ids if whole[control][d] and not whole[arm][d]],
                "identical_input_turns": len(shared),
                "gains_on_identical_input": sum(passed(candidate[k]) and not passed(baseline[k]) for k in shared),
                "losses_on_identical_input": sum(passed(baseline[k]) and not passed(candidate[k]) for k in shared),
                "new_critical_flags": [k for k in baseline if candidate[k]["critical_status"] == "detected"
                                       and baseline[k]["critical_status"] != "detected"]}

    return {"panel_sha256": panel_hash, "arms": arms, "paired_vs_A": {arm: compare("A", arm) for arm in ("B", "C")},
            "paired_C_vs_B": compare("B", "C"),
            "scope": "Open diagnostic on own displayed histories; no release or independent acceptance test."}


def show(result):
    print(result["scope"])
    for arm, values in result["arms"].items():
        print(f"{arm}: whole dialogues {values['whole_pass']}/{values['dialogues']}, "
              f"turns {values['turn_pass']}/{values['turns']}, critical flags {values['critical_flags']}, "
              f"unresolved {values['unresolved']}.")
        if arm != "A":
            print(f"  Exact allowed program proposed/scored/selected: {values['exact_gold_proposed']}/"
                  f"{values['exact_gold_scored']}/{values['exact_gold_selected']} over {values['turns']} turns;"
                  f" greedy fallbacks {values['greedy_fallback']}.")
            pair = result["paired_vs_A"][arm]
            print(f"  Versus A: +{len(pair['whole_gains'])}/-{len(pair['whole_losses'])} whole dialogues;"
                  f" +{pair['gains_on_identical_input']}/-{pair['losses_on_identical_input']} on "
                  f"{pair['identical_input_turns']} identical inputs; {len(pair['new_critical_flags'])} new critical flags.")
    direct = result["paired_C_vs_B"]
    print(f"C versus B: +{len(direct['whole_gains'])}/-{len(direct['whole_losses'])} whole dialogues,"
          f" {len(direct['new_critical_flags'])} new critical flags.")
