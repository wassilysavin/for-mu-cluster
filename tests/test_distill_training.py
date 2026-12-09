from copy import deepcopy
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import distill_training as training
from private_runtime import private_directory
from training import scenario_train
import week_train


class DistillationTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = scenario_train.train_registry()
        cls.examples = []
        for root in scenario_train.load_roots()[:4]:
            frames = scenario_train.trajectory(root, registry)
            before, row, resolved = next(frames)
            raw, _ = scenario_train.verified_gold(registry, before, row, resolved)
            cls.examples.append({"case_id": row["case_id"], "model_input": scenario_train.renderPrompt(
                registry, scenario_train.runtime(), before, resolved["question"]), "target": raw,
                "family_id": root["family_id"]})
        cls.tokenizer = week_train.load_tokenizer()
        path = training.ROOT / "assets/tokenizer.json"
        cls.assets = {"tokenizer": (path, training.record(path))}

    def setUp(self):
        temporary = TemporaryDirectory(dir=private_directory(training.ROOT, ".runtime/tmp"))
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def prepare(self, examples=None, **options):
        return training.prepare_examples(self.directory, self.examples if examples is None else examples,
            self.assets, draws=options.get("draws", 12), seed=options.get("seed", 1729),
            binding=options.get("binding", {"teacher_journal": "a" * 64}))

    def test_packed_targets_reconstruct_exact_native_inputs_and_complete_masks(self):
        prepared = self.prepare()
        by_id = {row["case_id"]: week_train.tokenized(row, self.tokenizer) for row in self.examples}
        with prepared.asset[0].open("rb") as stream:
            for offset in range(0, 12, 4):
                batch, ids = prepared.schedule.batch(stream, offset, 4)
                self.assertEqual(len(set(ids)), 4)
                for cid, (prompt, target) in zip(ids, batch, strict=True):
                    expected = by_id[cid]
                    self.assertEqual(prompt + target, expected["input_ids"])
                    self.assertEqual(len(prompt), expected["prompt_tokens"])
                    self.assertEqual(target[-1], 50)
        raw = training._read_asset(prepared.asset[0], prepared.binding)
        lines = [json.loads(line) for line in raw.splitlines()]
        examples = [row for row in lines if row["type"] == "example"]
        self.assertEqual(len(examples), 4)
        self.assertTrue(all("input_ids" not in row and "model_input" not in row for row in examples))
        prefix_texts = [row for row in lines if row["type"] == "developer_blocks"]
        self.assertLess(len(prefix_texts), 4)
        self.assertEqual(prepared.exposure["presentations"], 12)
        self.assertEqual(prepared.exposure["updates"], 3)
        self.assertEqual(len(prepared.pilot_schedule.rows), 8)
        for key in ("prompt_tokens", "target_tokens"):
            self.assertGreater(prepared.exposure[key], 0)
        expected_prompt_tokens = sum(len(p) for p, _ in batch) * 3
        self.assertEqual(prepared.exposure["prompt_tokens"], expected_prompt_tokens)
        self.assertEqual(prepared.exposure["raw_bytes"], len(raw))
        self.assertEqual(prepared.exposure["stored_bytes"], prepared.asset[0].stat().st_size)
        self.assertLess(prepared.exposure["stored_bytes"], len(raw))
        self.assertEqual(prepared.asset[0].name, "training.json")

    def test_resume_reuses_immutable_source_binding_and_refuses_changed_boundaries(self):
        first = self.prepare()
        contents = first.asset[0].read_bytes()
        repeated = self.prepare(iter(()))
        self.assertEqual(first.exposure, repeated.exposure)
        self.assertEqual(contents, first.asset[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "different source"):
            self.prepare(binding={"teacher_journal": "changed"})
        with self.assertRaisesRegex(ValueError, "different source"):
            self.prepare(seed=2718)
        raw = training._read_asset(first.asset[0], first.binding)
        damaged = raw.replace(b'"input_suffix":', b'"input_suffix": "changed", "ignored":', 1)
        training._write_asset(first.asset[0], damaged, first.binding, None)
        with self.assertRaises((ValueError, KeyError)):
            self.prepare(iter(()))

    def test_rejects_duplicate_and_unfinished_targets_before_publishing(self):
        duplicated = [*self.examples, self.examples[0]]
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            self.prepare(duplicated)
        self.assertFalse((self.directory / "training.json").exists())
        incomplete = deepcopy(self.examples)
        incomplete[0]["target"] = incomplete[0]["target"].removesuffix("<start_function_response>")
        with self.assertRaises(ValueError):
            self.prepare(incomplete)
        self.assertFalse((self.directory / "training.json").exists())
        self.assertFalse((self.directory / "training.partial").exists())

    def test_draw_cycles_preserve_complete_batches_and_full_membership(self):
        index = {str(i): (str(i), i, i + 10, b"hash", i + 1) for i in range(5)}
        rows = training._ordered_draws(index, 20, 1729)
        self.assertEqual(len(rows), 20)
        self.assertEqual({row[0] for row in rows}, set(index))
        self.assertTrue(all(len({r[0] for r in rows[i:i + 4]}) == 4 for i in range(0, 20, 4)))
        self.assertEqual(rows, training._ordered_draws(index, 20, 1729))
        self.assertNotEqual(rows, training._ordered_draws(index, 20, 2718))
        with self.assertRaisesRegex(ValueError, "cover every case"):
            training._ordered_draws(index, 4, 1729)

    def test_group_mix_preserves_three_scenarios_per_replay_after_filtering_and_resume(self):
        examples = deepcopy(self.examples)
        for i, example in enumerate(examples):
            example["group"] = "scenario" if i < 3 else "scientific_replay"
        mix = {"scenario": 9, "scientific_replay": 3}
        options = dict(draws=12, seed=1729, binding={"paired_accepted_ids": "frozen"}, group_draws=mix)
        prepared = training.prepare_examples(self.directory, examples, self.assets, **options)
        lookup = {row["case_id"]: row["group"] for row in examples}
        for start in range(0, 12, 4):
            batch = prepared.schedule.rows[start:start + 4]
            self.assertEqual(len({row[0] for row in batch}), 4)
            self.assertEqual(sum(lookup[row[0]] == "scenario" for row in batch), 3)
        self.assertEqual(prepared.exposure["group_draws"], mix)
        self.assertEqual(prepared.exposure["group_cases"], {"scenario": 3, "scientific_replay": 1})
        resumed = training.prepare_examples(self.directory, iter(()), self.assets, **options)
        self.assertEqual(resumed.exposure, prepared.exposure)
        self.assertEqual(resumed.schedule.rows, prepared.schedule.rows)
        with self.assertRaisesRegex(ValueError, "different source"):
            training.prepare_examples(self.directory, iter(()), self.assets,
                **{**options, "group_draws": {"scenario": 6, "scientific_replay": 6}})

    def test_group_draws_reject_missing_groups_incomplete_mix_and_impossible_batches(self):
        index = {str(i): (str(i), i, i + 10, b"hash", i + 1) for i in range(4)}
        groups = {str(i): "scenario" if i < 2 else "scientific_replay" for i in range(4)}
        with self.assertRaisesRegex(ValueError, "without repeated"):
            training._grouped_draws(index, groups, 12, 1729, {"scenario": 9, "scientific_replay": 3})
        with self.assertRaisesRegex(ValueError, "groups differ"):
            training._grouped_draws(index, groups, 12, 1729, {"scenario": 12})
        with self.assertRaisesRegex(ValueError, "fixed integral mix"):
            training._grouped_draws(index, groups, 12, 1729, {"scenario": 7, "scientific_replay": 5})
        with self.assertRaisesRegex(ValueError, "summing"):
            training.prepare_examples(self.directory, self.examples, self.assets, draws=12, seed=1729,
                binding={"source": "frozen"}, group_draws={"scenario": 9})
        self.assertFalse((self.directory / "training.json").exists())

    def test_schedule_uses_verified_ram_and_resume_rejects_modified_disk(self):
        prepared = self.prepare()
        with prepared.asset[0].open("rb") as stream:
            expected = prepared.schedule.batch(stream, 0, 4)
        value = json.loads(prepared.asset[0].read_bytes())
        value["raw_sha256"] = "0" * 64
        prepared.asset[0].write_text(json.dumps(value))
        with prepared.asset[0].open("rb") as stream:
            self.assertEqual(prepared.schedule.batch(stream, 0, 4), expected)
        with self.assertRaisesRegex(ValueError, "payload changed"):
            self.prepare(iter(()))

    def test_compressed_payload_size_hash_and_binding_are_authenticated(self):
        prepared = self.prepare()
        original = json.loads(prepared.asset[0].read_bytes())
        for field, altered in (("payload", "broken!"), ("raw_sha256", "0" * 64),
                               ("raw_bytes", training.MAX_RAW_BYTES + 1), ("binding", {})):
            with self.subTest(field=field):
                value = {**original, field: altered}
                prepared.asset[0].write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    self.prepare(iter(()))

    def test_preparation_writes_only_compressed_json_and_reserves_its_actual_size(self):
        reservations = []
        def examples():
            for value in self.examples:
                self.assertEqual(list(self.directory.iterdir()), [])
                yield value
        prepared = training.prepare_examples(self.directory, examples(), self.assets, draws=12,
            seed=1729, binding={"source": "frozen"}, reserve=reservations.append)
        self.assertEqual(reservations, [prepared.asset[0].stat().st_size])
        self.assertEqual(list(self.directory.iterdir()), [prepared.asset[0]])
        self.assertEqual(training.record(prepared.asset[0]), prepared.asset[1])

    def test_expanded_training_and_decompression_are_bounded_in_ram(self):
        with patch.object(training, "MAX_RAW_BYTES", 100), self.assertRaisesRegex(ValueError, "RAM limit"):
            self.prepare()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_identity_keeps_optimizer_and_four_gpu_averaging_unchanged(self):
        prepared = self.prepare()
        manifest = {"code": {"files": [{"path": "fixture"}]}, "dev": {"path": "assets/fixture.json",
                                                                            "sha256": "a" * 64, "bytes": 1}}
        assets = {**self.assets, "base": (Path("base"), {"path": "base", "sha256": "b" * 64, "bytes": 2}),
                  "initial_checkpoint": (Path("checkpoint"), {"path": "checkpoint", "sha256": "c" * 64, "bytes": 3})}
        identity, experiment = training._identity(manifest, assets, prepared, {"torch": "fixture"},
                                                   "ordinary", 12035, pilot=False)
        pilot_identity, pilot = training._identity(manifest, assets, prepared, {"torch": "fixture"},
                                                   "ordinary", 12035, pilot=True)
        source = training.history.read(training.ROOT / "experiments.json")
        for key in ("learning_rate", "loss_scale", "optimizer", "loss"):
            self.assertEqual(identity["recipe"][key], source["recipe"][key])
        self.assertEqual(identity["recipe"]["examples_per_update"], 4)
        self.assertEqual(identity["recipe"]["initial_step"], 12035)
        self.assertEqual(experiment["training"]["updates"], 3)
        self.assertEqual(pilot["training"]["updates"], 2)
        for key in ("architecture_id", "base", "initial_checkpoint", "tokenizer", "code", "runtime", "execution"):
            self.assertEqual(identity[key], pilot_identity[key])
        self.assertEqual(pilot_identity["experiment_id"], identity["recipe"]["pilot"]["id"])

    def test_pilot_rejects_failed_parity_instead_of_restarting_it(self):
        pilot = self.directory / "pilot"
        pilot.mkdir()
        event = {"event": "pilot_numerical_audit", "details": {
            "parallel": {"passed": False}, "sequential_repeat": {"passed": True}}}
        (pilot / "events.jsonl").write_text(json.dumps(event) + "\n")
        args = SimpleNamespace(run_id="pilot")
        with (patch.object(training.run, "require_pilot", side_effect=ValueError),
              patch.object(training.run, "train", side_effect=self.fail), self.assertRaisesRegex(RuntimeError, "failed")):
            training._pilot(self.directory, args, {}, {}, {}, None, None, None)

    def test_disk_refusal_stops_before_publishing_target_file(self):
        def reserve(amount):
            raise RuntimeError("3 GB controlled storage exceeded")
        with self.assertRaisesRegex(RuntimeError, "3 GB"):
            training.prepare_examples(self.directory, self.examples, self.assets,
                                      draws=4, seed=1729, binding={"source": "frozen"}, reserve=reserve)
        self.assertFalse((self.directory / "training.json").exists())

    def test_round_keeps_parent_lineage_and_reuses_completed_checkpoint(self):
        prepared = self.prepare()
        def checkpoint(path, step, lineage):
            payload = json.dumps({"__metadata__": {"step": str(step), "lineage": json.dumps(lineage)}}).encode()
            path.write_bytes(struct.pack("<Q", len(payload)) + payload)
        initial = self.directory / "parent.safetensors"
        origin = {"identity_sha256": "p" * 64, "initial_checkpoint_sha256": "o" * 64}
        checkpoint(initial, 12035, origin)
        base = self.directory / "base.safetensors"
        base.write_bytes(b"frozen base")
        dev = training.ROOT / "assets/scenario-dev-v1.json"
        manifest = {"code": training.ledger.code_record(training.ROOT, ["distill_training.py"]),
                    "dev": training.record(dev)}
        assets = {**self.assets, "base": (base, training.record(base))}
        jobs = self.directory / "jobs"
        def train(args, identity, experiment, frozen_assets, plan, **options):
            self.assertTrue(options["lease_held"])
            self.assertEqual(args.devices, (0, 1, 2, 3))
            self.assertEqual(args.fork_lineage, origin)
            self.assertEqual(frozen_assets["initial_checkpoint"][1], training.record(initial))
            folder = args.runs / args.run_id
            folder.mkdir()
            training.diagnose.immutable(folder / "run.json", {
                "identity": identity, "identity_sha256": training.history.digest(identity)})
            step = 12035 + experiment["training"]["updates"]
            lineage = {"identity_sha256": training.history.digest(identity),
                       "initial_checkpoint_sha256": training.record(initial)["sha256"]}
            latest = folder / "checkpoint.safetensors"
            checkpoint(latest, step, lineage)
            os.link(latest, folder / f"checkpoint-step-{step}.safetensors")
        def require_pilot(directory, pilot_name, identity):
            if not (directory / pilot_name / "checkpoint.safetensors").exists():
                raise FileNotFoundError("pilot")
            return [{"step": 12036}, {"step": 12037}]
        options = dict(arm="ordinary", round_index=0, initial_checkpoint=(initial, training.record(initial)),
                       parent_manifest=manifest, assets=assets, prepared=prepared, hardware={"torch": "mock"})
        with patch.object(training.run, "train", side_effect=train) as execute, patch.object(
                training.run, "require_pilot", side_effect=require_pilot):
            first = training.train_round(jobs, **options)
            second = training.train_round(jobs, **options)
        self.assertEqual(first, second)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual(first["step"], 12038)
        output = training.ROOT / first["checkpoint"]["path"]
        self.assertEqual(output.stat().st_ino, (output.parent / "checkpoint.safetensors").stat().st_ino)
        checkpoint(output, 12039, origin)
        with patch.object(training.run, "require_pilot", side_effect=require_pilot), self.assertRaisesRegex(
                ValueError, "cursor or lineage"):
            training.train_round(jobs, **options)


if __name__ == "__main__":
    unittest.main()
