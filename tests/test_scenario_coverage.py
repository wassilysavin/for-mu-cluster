"""Protect scenario membership and attribution across alternative valid programs."""

import unittest
from collections import Counter

from diagnostics.scenario_coverage import describe, missing_requirement
from training.scenario_dev import load_panel


class CoverageTests(unittest.TestCase):
    def test_published_four_cohorts_partition_all_supported_dialogues(self):
        records = describe(load_panel())
        counts = Counter((r["deep_primary"], r["missing_anchor"]) for r in records.values())
        self.assertEqual(counts, {(False, False): 416, (True, False): 257,
                                  (False, True): 224, (True, True): 127})
        self.assertEqual(Counter(r["primary_turn"] for r in records.values()),
                         {1: 128, 2: 64, 3: 448, 4: 320, 6: 64})

    def test_coverage_reflects_all_admissible_batches_on_the_current_history(self):
        missing = frozenset({"rare_a", "rare_b"})
        rare, other_rare = {"name": "rare_a"}, {"name": "change_rare_b"}
        common, copy = {"name": "common"}, {"name": "repeat_answer"}
        self.assertEqual(missing_requirement([[common, rare], [other_rare]], missing), "required")
        self.assertEqual(missing_requirement([[rare], [copy]], missing), "optional")
        self.assertEqual(missing_requirement([[copy], [common]], missing), "none")
        self.assertEqual(missing_requirement([[{"name": "decline_request"}]], ()), "none")
        with self.assertRaises(ValueError):
            missing_requirement([], missing)


if __name__ == "__main__":
    unittest.main()
