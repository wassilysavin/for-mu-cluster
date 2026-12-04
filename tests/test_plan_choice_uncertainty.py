import unittest
from unittest.mock import patch

from diagnostics.plan_choice_uncertainty import family_contrasts, show_family_contrasts


class PlanChoiceUncertaintyTest(unittest.TestCase):
    def setUp(self):
        self.families = {"r1": "history", "r2": "history", "r3": "history", "r4": "revision"}
        self.report = {"arms": {a: {"dialogues": 4, "whole_pass": n} for a, n in (("A", 1), ("B", 2), ("C", 2))},
                       "paired_vs_A": {"B": {"whole_gains": ["r1", "r2"], "whole_losses": ["r4"]},
                                       "C": {"whole_gains": ["r3"], "whole_losses": []}},
                       "paired_C_vs_B": {"whole_gains": ["r3", "r4"], "whole_losses": ["r1", "r2"]}}

    def test_clusters_whole_dialogues_and_reweights_after_omission(self):
        contrasts = family_contrasts(self.report, self.families)
        first = contrasts["B_vs_A"]
        self.assertEqual(first["delta"], .25)
        self.assertEqual(first["designs"]["history"], {"dialogues": 3, "wins": 2, "losses": 0, "unchanged": 1,
                                                       "delta": 2/3, "delta_without_design": -1})
        self.assertEqual(first["leave_one_design_out"], {"min": -1, "max": 2/3})
        self.assertEqual(contrasts["C_vs_A"]["leave_one_design_out"], {"min": 0, "max": 1/3})
        self.assertEqual(contrasts["C_vs_B"]["leave_one_design_out"], {"min": -1/3, "max": 1})
        self.assertEqual(contrasts["C_vs_B"]["delta"], 0)
        with patch("builtins.print") as output:
            show_family_contrasts(contrasts)
        self.assertEqual(output.call_count, 3)

    def test_rejects_mismatched_results(self):
        for mutation in (["r1", "r1"], ["r4", "r1"], ["r1", "unseen"], ["r1"]):
            with self.subTest(wins=mutation), self.assertRaises(ValueError):
                self.report["paired_vs_A"]["B"]["whole_gains"] = mutation
                family_contrasts(self.report, self.families)


if __name__ == "__main__":
    unittest.main()
