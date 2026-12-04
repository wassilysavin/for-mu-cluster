"""Describe whole-dialogue differences across the actual authored scenario designs."""

from collections import Counter

from eval_tools.io import require


def family_contrasts(report, episode_families):
    """Count paired wins/losses and recompute each effect after omitting one design."""
    sizes = Counter(episode_families.values())
    require(len(sizes) >= 2 and all(isinstance(group, str) and group for group in sizes),
            "Leave-one-design-out analysis needs at least two named design families")
    total = len(episode_families)
    require(all(report["arms"][arm]["dialogues"] == total for arm in ("A", "B", "C")),
            "Design mapping differs from the planned dialogue count")
    contrasts = {}
    pairs = (("A", "B", report["paired_vs_A"]["B"]), ("A", "C", report["paired_vs_A"]["C"]),
             ("B", "C", report["paired_C_vs_B"]))
    for baseline, candidate, pair in pairs:
        wins, losses = pair["whole_gains"], pair["whole_losses"]
        changes = set(wins) | set(losses)
        require(len(changes) == len(wins) + len(losses) and changes.issubset(episode_families),
                "Changed dialogues must be distinct and belong to this panel")
        net = len(wins) - len(losses)
        require(net == report["arms"][candidate]["whole_pass"] - report["arms"][baseline]["whole_pass"],
                "Paired changes disagree with whole-dialogue scores")
        family_wins = Counter(episode_families[dialogue] for dialogue in wins)
        family_losses = Counter(episode_families[dialogue] for dialogue in losses)
        designs = {}
        for design, n in sorted(sizes.items()):
            w, l = family_wins[design], family_losses[design]
            designs[design] = {"dialogues": n, "wins": w, "losses": l, "unchanged": n - w - l,
                               "delta": (w - l) / n, "delta_without_design": (net - w + l) / (total - n)}
        omitted = [d["delta_without_design"] for d in designs.values()]
        contrasts[f"{candidate}_vs_{baseline}"] = {"dialogues": total, "wins": len(wins), "losses": len(losses),
                                                  "delta": net / total, "designs": designs,
                                                  "leave_one_design_out": {"min": min(omitted), "max": max(omitted)}}
    return contrasts


def show_family_contrasts(contrasts):
    for name, result in contrasts.items():
        bounds = result["leave_one_design_out"]
        print(f"{name}: whole-dialogue delta {100 * result['delta']:+.1f} pp. "
              f"Omitting each of {len(result['designs'])} designs in turn gives "
              f"{100 * bounds['min']:+.1f} to {100 * bounds['max']:+.1f} pp.")
