import json
import unittest
from collections import defaultdict
from itertools import combinations

from data_tools.transfer_split import normalize, questions
from evaluation import api
from evaluation.history_train import renderPrompt
from training import scenario_dev, scenario_roots, scenario_train


class ScenarioSeparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = scenario_dev.load_panel()
        cls.train = scenario_train.load_roots()

    def test_scientific_pairs_are_held_out_across_new_sets_and_weekly_comparator(self):
        old = set()
        with scenario_roots.WEEK.open() as stream:
            for line in stream:
                calls = json.loads(line).get("calls", [])
                old.update(scenario_dev.pair_key(a, b) for a, b in combinations(calls, 2))
        dev = {r["pair_key"] for r in self.panel.plan if r["dialogue_id"]}
        train = {r["science_pair_sha256"] for r in self.train}
        self.assertEqual((4044, 1024), (len(train), len(dev)))
        self.assertFalse(train & dev)
        self.assertFalse(old & (train | dev))

    def test_transcripts_and_visible_primary_prefixes_are_distinct(self):
        train_dialogues = {tuple(normalize(t["question"]) for t in r["turns"]) for r in self.train}
        self.assertEqual(len(train_dialogues), 4044)
        transcripts = defaultdict(list)
        primary_prefixes = []
        for row in self.panel.plan:
            if row["dialogue_id"]:
                turns = transcripts[row["dialogue_id"]]
                turns.append(normalize(row["question"]))
                if row["primary"]:
                    primary_prefixes.append(tuple(turns))
        self.assertEqual(1024, len(set(primary_prefixes)))
        self.assertEqual(1024, len({tuple(turns) for turns in transcripts.values()}))
        new_train_wording = {q for r in self.train for q in questions(r["turns"])}
        visible_dev = {normalize(row["question"]) for row in self.panel.plan}
        self.assertFalse(new_train_wording & visible_dev)

    def test_runtime_does_not_show_corpus_or_family_ids(self):
        registry = self.panel.registry
        root = self.train[0]
        _, prompt = next(scenario_train.walk(root, registry))
        self.assertNotIn(root["root_id"], prompt)
        row = self.panel.plan[0]
        core = api()
        before = scenario_dev.make_harness(core).initial(registry, row)
        prompt = renderPrompt(registry, core, before, row["question"])
        self.assertNotIn(row["dialogue_id"], prompt)
