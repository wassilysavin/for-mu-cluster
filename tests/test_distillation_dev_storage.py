from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from distillation import data, dev_storage, records
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation, shardOf
from eval_tools.io import digest
from evaluation import api
from evaluation.history_train import renderPrompt
from private_runtime import ROOT, private_directory
from ledger import file_record
from training import scenario_dev


class CompressedDevTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        full = data.load_panel()
        groups = {}
        for row in full.plan:
            if row["dialogue_id"]:
                groups.setdefault(shardOf(row, 4), row["dialogue_id"])
        cls.panel = SimpleNamespace(registry=full.registry, bundleHash=full.bundleHash,
                                    plan=[row for row in full.plan if row["dialogue_id"] in groups.values()]
                                    + [next(row for row in full.plan if row["cohort"] == "outside_scope")])
        cls.answers, cls.expected = {}, []
        core, harness, states = api(), scenario_dev.make_harness(api()), {}
        cls.name, cls.binding, cls.checkpoint = "fixture", "frozen-manifest", {"checkpoint": "frozen-student"}
        for row in cls.panel.plan:
            before = states.get(row["dialogue_id"]) or harness.initial(full.registry, row)
            resolved = harness.resolve(row, before)
            prompt = renderPrompt(full.registry, core, before, resolved["question"])
            generation = {"raw_text": core.encodeCalls(resolved["allowed_batches"][0]), "raw_ids": [110, 50],
                          "complete": True, "finish_reason": "complete_batch", "input_sha256": digest(prompt)}
            cls.answers[prompt] = generation
            bound = {**generation, "diagnostic_worker_sha256": cls.worker(shardOf(row, 4))}
            observation = full_observation(cls.panel, harness, row, before, resolved, prompt, bound)
            cls.expected.append(compactObservation(observation))
            if row["dialogue_id"]:
                states[row["dialogue_id"]] = observation["after"]

    @classmethod
    def worker(cls, gpu):
        return digest([cls.binding, cls.name, cls.checkpoint, gpu])

    def setUp(self):
        temporary = TemporaryDirectory(dir=private_directory(ROOT, ".runtime/tmp"))
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.enterContext(redirect_stdout(StringIO()))

    def populate(self, generate=None):
        for gpu in range(4):
            dev_storage.replay_shard(self.panel, self.directory / f"gpu-{gpu}.jsonl", self.name, gpu,
                                     self.worker(gpu), generate or (lambda prompt: self.answers[prompt]), lambda: None)

    def read(self, gpu):
        return dev_storage._read(self.directory / f"gpu-{gpu}.jsonl")

    def write(self, gpu, values):
        path = self.directory / f"gpu-{gpu}.jsonl"
        path.write_text("".join(json.dumps(records.envelope(value)) + "\n" for value in values))

    def collect(self):
        return dev_storage.collect_scores(self.panel, self.directory, self.name, self.checkpoint, self.binding)

    def test_four_shards_preserve_full_oracle_receipts_and_resume_without_generation(self):
        self.populate()
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        rows, result = self.collect()
        self.assertEqual(rows, self.expected)
        self.assertEqual(result["scores"]["missing"], 0)
        self.assertEqual(result["scores"]["critical_detected"], 0)
        self.assertFalse(result["scores"]["release_ready"])
        self.assertEqual(len(result["shards"]), 4)
        self.populate(lambda _: self.fail("Cached DEV reran a model"))
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})
        self.assertEqual(self.collect(), (rows, result))
        plain = sum(len(json.dumps(row).encode()) for row in rows)
        self.assertLess(sum(len(value) for value in before.values()), plain)

    def test_changed_score_context_prompt_and_worker_are_rejected_during_cpu_replay(self):
        self.populate()
        gpu = next(g for g in range(4) if self.read(g))
        original = self.read(gpu)
        for key in ("success", "before_sha256", "prompt_sha256", "worker", "question"):
            with self.subTest(field=key):
                changed = deepcopy(original)
                if key == "worker":
                    changed[0]["generation"]["diagnostic_worker_sha256"] = "0" * 64
                elif key == "success":
                    changed[0][key] = not changed[0][key]
                else:
                    changed[0][key] = "changed fixture"
                self.write(gpu, changed)
                with self.assertRaises(ValueError):
                    dev_storage.replay_shard(self.panel, self.directory / f"gpu-{gpu}.jsonl", self.name, gpu,
                                             self.worker(gpu), lambda _: self.fail("Model was rerun"), lambda: None)
                self.write(gpu, original)

    def test_missing_duplicate_unplanned_bundle_and_worker_receipts_cannot_be_collected(self):
        self.populate()
        gpu = next(g for g in range(4) if self.read(g))
        original = self.read(gpu)
        variants = [original[:-1], [*original, original[0]],
                    [{**original[0], "case_id": "unplanned-case"}, *original[1:]],
                    [{**original[0], "bundle_sha256": "0" * 64}, *original[1:]]]
        worker = deepcopy(original)
        worker[0]["generation"]["diagnostic_worker_sha256"] = "0" * 64
        variants.append(worker)
        for changed in variants:
            self.write(gpu, changed)
            with self.assertRaises(ValueError):
                self.collect()
        self.write(gpu, original)
        (self.directory / f"gpu-{gpu}.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing compressed DEV shard"):
            self.collect()

    def test_hash_corruption_partial_tail_and_infrastructure_failure_are_explicit(self):
        self.populate()
        gpu = next(g for g in range(4) if self.read(g))
        path = self.directory / f"gpu-{gpu}.jsonl"
        original = self.read(gpu)
        with path.open("ab") as stream:
            stream.write(b'{"partial":')
        self.populate(lambda _: self.fail("Complete cached cases were regenerated"))
        self.assertEqual(self.read(gpu), original)
        packed = records.envelope(original[0])
        packed["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            records.unpack(packed)
        failed = deepcopy(original)
        failed[0]["generation"]["error"] = "inference_failed"
        self.write(gpu, failed)
        with self.assertRaisesRegex(ValueError, "infrastructure failure"):
            self.collect()

    def test_completed_shards_compact_losslessly_and_cpu_resume_does_not_rewrite_them(self):
        self.populate()
        expected = self.collect()
        result = dev_storage.compact_shards(self.directory)
        self.assertGreater(result["compacted_shards"], 0)
        self.assertLess(result["after_bytes"], result["before_bytes"])
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        self.assertEqual(self.collect()[0], expected[0])
        self.populate(lambda _: self.fail("Compacted DEV reran a model"))
        repeated = dev_storage.compact_shards(self.directory)
        self.assertEqual(repeated["compacted_shards"], 0)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})
        self.assertFalse(list(self.directory.glob("*.partial")))
        (self.directory / "result.json").write_text("{}")
        self.assertEqual(dev_storage.compact_shards(self.directory)["compacted_shards"], 0)

    def test_mixed_case_and_chunk_shards_resume_and_bad_chunk_metadata_is_rejected(self):
        self.populate()
        original = {gpu: self.read(gpu) for gpu in range(4)}
        dev_storage.compact_shards(self.directory)
        self.write(0, original[0])
        self.populate(lambda _: self.fail("Mixed journal formats regenerated a saved answer"))
        self.assertEqual(self.collect()[0], self.expected)
        gpu = next(g for g in range(4) if self.read(g))
        rows = self.read(gpu)
        for value in ({"root_id": "dev-chunk-wrong", "observations": rows},
                      {"root_id": "dev-chunk-" + digest([row["case_id"] for row in rows]),
                       "observations": rows, "extra": True}):
            (self.directory / f"gpu-{gpu}.jsonl").write_text(json.dumps(records.envelope(value)) + "\n")
            with self.assertRaises(ValueError):
                self.read(gpu)

    def test_published_plain_shards_and_incomplete_directory_are_not_compacted(self):
        self.populate()
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        (self.directory / "result.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Published DEV shards"):
            dev_storage.compact_shards(self.directory)
        for name, value in before.items():
            self.assertEqual((self.directory / name).read_bytes(), value)
        path = self.directory / "gpu-0.jsonl"
        damaged = before[path.name] + b'{"partial":'
        path.write_bytes(damaged)
        with self.assertRaisesRegex(ValueError, "Published DEV shard has an incomplete tail"):
            dev_storage.compact_shards(self.directory)
        self.assertEqual(path.read_bytes(), damaged)
        path.write_bytes(before[path.name])
        (self.directory / "result.json").unlink()
        (self.directory / "gpu-3.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "All four DEV shards"):
            dev_storage.compact_shards(self.directory)

    def test_chunk_limits_keep_the_case_order_without_splitting_an_observation(self):
        rows = [{"case_id": str(i), "text": "x" * (dev_storage.CHUNK_BYTES // 2)} for i in range(3)]
        chunks = list(dev_storage._chunks(rows))
        self.assertEqual(chunks, [[row] for row in rows])
        rows = [{"case_id": str(i)} for i in range(130)]
        chunks = list(dev_storage._chunks(rows))
        self.assertEqual([len(chunk) for chunk in chunks], [64, 64, 2])
        self.assertEqual([row for chunk in chunks for row in chunk], rows)

    def test_unprofitable_singleton_compaction_keeps_the_original_bytes(self):
        for gpu in range(4):
            self.write(gpu, [{"case_id": f"tiny-{gpu}"}])
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        result = dev_storage.compact_shards(self.directory)
        self.assertEqual(result["compacted_shards"], 0)
        self.assertEqual(result["after_bytes"], result["before_bytes"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})

    def test_published_replay_is_read_only_and_missing_or_corrupt_evidence_never_generates(self):
        self.populate()
        dev_storage.compact_shards(self.directory)
        rows, result = self.collect()
        publication = self.directory / "result.json"
        publication.write_text(json.dumps(result))
        before = {path.name: path.read_bytes() for path in self.directory.iterdir()}
        self.populate(lambda _: self.fail("Published DEV started a model"))
        self.assertEqual(self.collect(), (rows, result))
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.directory.iterdir()})
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            dev_storage.collect_scores(self.panel, self.directory, self.name, {"different": "checkpoint"}, self.binding)
        path = self.directory / "gpu-0.jsonl"
        damaged = before[path.name] + b'{"partial":'
        path.write_bytes(damaged)
        with self.assertRaises(ValueError):
            self.populate(lambda _: self.fail("Corrupt published DEV started a model"))
        self.assertEqual(path.read_bytes(), damaged)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing published DEV shard"):
            self.populate(lambda _: self.fail("Missing published DEV started a model"))
        self.assertFalse(path.exists())

    def test_even_a_rehashed_published_partial_case_set_cannot_be_extended(self):
        self.populate()
        _, result = self.collect()
        gpu = next(g for g in range(4) if self.read(g))
        self.write(gpu, self.read(gpu)[:-1])
        result["shards"][gpu] = file_record(self.directory / f"gpu-{gpu}.jsonl", relative_to=ROOT)
        (self.directory / "result.json").write_text(json.dumps(result))
        before = (self.directory / f"gpu-{gpu}.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "complete planned evidence"):
            self.populate(lambda _: self.fail("Truncated published evidence regenerated a case"))
        self.assertEqual((self.directory / f"gpu-{gpu}.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
