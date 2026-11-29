import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import scenario_compare as sc


class ScenarioComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets, cls.panel = sc.inputs()

    def test_real_inputs_have_disjoint_scientific_roots_and_complete_primary(self):
        roots = sc.preflight(self.panel)
        self.assertEqual(len(roots), 4044)
        self.assertEqual(len({row["bootstrap_family_id"] for row in self.panel.plan if row["primary"]}), 16)

    def test_partial_dialogue_replays_its_actual_prior_error_without_regeneration(self):
        first = self.panel.plan[0]
        context = SimpleNamespace(registry=self.panel.registry, bundleHash=self.panel.bundleHash,
                                  plan=[r for r in self.panel.plan if r["dialogue_id"] == first["dialogue_id"]])
        gpu = sc.shardOf(first, 4)
        saved_prompts = []

        def generation(prompt):
            saved_prompts.append(prompt)
            return {"raw_text": "invalid", "complete": False, "raw_ids": [1], "finish_reason": "length",
                    "input_sha256": sc.digest(prompt)}

        def interrupt(prompt):
            if saved_prompts:
                raise RuntimeError("interrupted")
            return generation(prompt)

        with TemporaryDirectory(dir=sc.ROOT / ".runtime/tmp") as tmp:
            path = Path(tmp) / "dev.jsonl"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                sc.replay_shard(context, path, "new", gpu, "c"*64, interrupt, lambda: None)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            sc.replay_shard(context, path, "new", gpu, "c"*64, generation, lambda: None)
            receipts = list(sc.diagnose.rows(path))
            self.assertEqual(len(saved_prompts), len(context.plan))
            self.assertEqual(receipts[1]["before_sha256"], receipts[0]["after_sha256"])
            block = Mock(side_effect=AssertionError("replayed work tried to run inference"))
            sc.replay_shard(context, path, "new", gpu, "c"*64, block, lambda: None)
            block.assert_not_called()
            with self.assertRaisesRegex(ValueError, "binding"):
                sc.replay_shard(context, path, "weekly-full", gpu, "d"*64, block, lambda: None)

    def test_restart_separates_inherited_quota_from_small_physical_headroom(self):
        mib = 1024 ** 2
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            runs = root / "runs"
            output = runs / sc.NAME
            output.mkdir(parents=True)
            (root / ".runtime").mkdir()
            def allocation(directory, name, size):
                directory.mkdir(exist_ok=True)
                with (directory / name).open("wb") as handle:
                    handle.truncate(size * mib)

            allocation(runs / sc.week.NAME, "past-checkpoint", 150)
            allocation(runs / "history-probe-v1", "observations", 30)
            allocation(output, "resumed-snapshot", 120)
            allocation(runs / "unrelated-user-work", "private", 3000)
            previous = SimpleNamespace(output=runs / "train-fit-reference-v1",
                                       usage=lambda: {"charged_bytes": sc.diagnose.RESERVE + 400*mib})
            with (patch.multiple(sc, ROOT=root, RUNS=runs), patch.object(sc.diagnose, "ROOT", root),
                  patch.object(sc.new_fit_workers, "FitBudget", return_value=SimpleNamespace(previous=previous)),
                  patch.object(sc.diagnose, "disk_usage", return_value=SimpleNamespace(free=sc.diagnose.RESERVE+65*mib))):
                space = sc.Space(output)
                # The physical 65 MiB already reflects the prior checkpoint and resumed output.
                room = space.require(12*mib)
                self.assertLessEqual(room, sc.diagnose.DISK_LIMIT - previous.usage()["charged_bytes"] - 300*mib)
                self.assertGreater(room, 65*mib)
                with self.assertRaisesRegex(RuntimeError, "free"):
                    space.require(66*mib)
                space.remaining = 125*mib
                with self.assertRaisesRegex(RuntimeError, "under 3 GB"):
                    space.require(12*mib)

    def test_confidence_interval_uses_design_families_and_nonpasses_include_reviews(self):
        plan, left, right = [], [], []
        for i in range(1024):
            base = {"panel": "closed_loop", "cohort": "supported", "case_id": str(i), "family_id": str(i),
                    "bootstrap_family_id": str(i % 16)}
            plan.append(dict(base, primary=True))
            left.append(dict(base, success=i % 4 == 0, critical_status="none_observed"))
            right.append(dict(base, success=True,
                              critical_status="review_required" if i % 2 == 0 else "none_observed"))
        result = sc.paired(SimpleNamespace(plan=plan), {"weekly-full": left, "new": right}, "weekly-full")
        self.assertEqual((result["n"], result["gains"], result["losses"]), (1024, 512, 256))
        self.assertEqual(result["unresolved_primary_net_bounds"], [256, 768])
        self.assertEqual(result["family_bootstrap_95"]["families"], 16)
        self.assertEqual(sum(g["n"] for g in result["by_design_family"].values()), 1024)

    def test_training_forks_only_one_arm_and_reuses_its_verified_final_snapshot(self):
        with TemporaryDirectory(dir=sc.ROOT / ".runtime/tmp") as temp:
            jobs = Path(temp)
            entry = {"path": "test.safetensors", "sha256": "c" * 64, "bytes": 100}
            manifest = {
                "origin": {"checkpoint": entry, "lineage": {}}, "code": {"files": [entry]},
                "architecture": {}, "architecture_id": "functiongemma", "runtime": {"devices": []},
                "execution": {"examples_per_update": 4}, "recipe": {"learning_rate": 0.0001}, "dev": entry,
            }
            assets = {key: (None, entry) for key in ("base", "train", "tokenizer", "initial_checkpoint")}
            plans = {name: SimpleNamespace(rows=list(range(size)), sha256=name*16)
                     for name, size in (("new", 16176), ("pilot", 8))}
            trainer = sc.Training(jobs, plans, manifest, assets, Mock())

            def simulated_train(job, identity, experiment, _assets, schedule, *, until, lease_held, deadline):
                sc.ledger._check_identity(identity)
                self.assertEqual((job.run_id, job.devices, until, lease_held), (sc.NAME + "-new", (0,1,2,3), 4044, True))
                self.assertEqual(identity["recipe"]["initial_step"], 7991)
                self.assertEqual(schedule, plans["new"])
                folder = jobs / job.run_id
                folder.mkdir()
                lineage = {"identity_sha256": sc.history.digest(identity), "initial_checkpoint_sha256": entry["sha256"]}
                meta = {"__metadata__": {"step": "12035", "lineage": json.dumps(lineage)}}
                data = json.dumps(meta).encode()
                (folder / "checkpoint-step-12035.safetensors").write_bytes(struct.pack("<Q", len(data)) + data)

            with (patch.object(trainer, "pilot", return_value={}),
                  patch.object(sc.run, "train", side_effect=simulated_train) as invocation):
                first = trainer.finish(1_900_000_000)
                self.assertEqual(first, trainer.finish(1_900_000_000))
                invocation.assert_called_once()
            self.assertEqual(len(list(jobs.iterdir())), 1)

    def test_existing_control_authenticates_filename_sha_and_header(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            runs = root / "runs"
            directory = runs / sc.week.NAME
            directory.mkdir(parents=True)
            full_dir = runs / (sc.week.NAME + "-full")
            full_dir.mkdir()
            origin_path = root / "start.safetensors"
            full_path = full_dir / "checkpoint-step-12035.safetensors"
            def header(path, step, lineage):
                data = json.dumps({"__metadata__": {"step": str(step), "lineage": json.dumps(lineage)}}).encode()
                path.write_bytes(struct.pack("<Q", len(data)) + data)

            def write(path, value):
                path.write_text(json.dumps(value))

            with patch.multiple(sc, ROOT=root, RUNS=runs):
                lineage = {"parent": "verified"}
                header(origin_path, 7991, lineage)
                parent = sc.file_info(origin_path)
                src = root / "completion.json"
                write(src, {"pairs": [{"treatment": {"checkpoint": parent}}]})
                origin = {"step": 7991, "name": "treatment-1729", "checkpoint": parent, "lineage": lineage,
                          "source_result": sc.file_info(src)}
                identity = {"architecture": {}, "initial_checkpoint": parent}
                sha = sc.history.digest(identity)
                write(full_dir / "run.json", {"run_id": full_dir.name, "identity_sha256": sha, "identity": identity})
                header(full_path, 12035, {"identity_sha256": sha, "initial_checkpoint_sha256": parent["sha256"]})
                full = sc.file_info(full_path)
                (root / "model.py").write_text("model")
                manifest = {"origin": origin, "initial_checkpoint": parent, "architecture": {}, "updates_per_arm": 4044,
                            "seed": 1729, "exposure": {"full": {"presentations": 16176, "distinct_cases": 16174}},
                            "code": {"files": [sc.file_info(root / "model.py")]}, "base": {}, "tokenizer": {},
                            "identities": {"full": sha}}
                write(directory / "experiment.json", manifest)
                result = {"models": {"baseline": {"checkpoint": parent}, "full": {"checkpoint": full}}}
                assets = {"base": (None, {}), "tokenizer": (None, {})}
                with patch.object(sc.inspect_week_comparison, "load_report", return_value=result):
                    self.assertEqual(sc.saved_sources(assets)[0:2], (origin, full))
                    with full_path.open("ab") as handle:
                        handle.write(b"changed")
                    with self.assertRaises(ValueError):
                        sc.saved_sources(assets)


if __name__ == "__main__":
    unittest.main()
