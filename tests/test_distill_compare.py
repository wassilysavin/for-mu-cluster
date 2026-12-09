from contextlib import contextmanager
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import distill_compare as compare
from distillation import data
from eval_tools.io import digest
from evaluation import api
from private_runtime import private_directory


class DistillationComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = data.load_inputs()
        cls.registry = cls.inputs.registry
        cls.root = cls.inputs.roots[0]
        cls.core = api()

    def setUp(self):
        temporary = TemporaryDirectory(dir=private_directory(compare.ROOT, ".runtime/tmp"))
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.enterContext(patch.object(compare, "OUTPUT", self.directory))
        self.enterContext(patch.object(compare, "release_cuda"))

    def generated(self, calls, prompt):
        return {"raw_text": self.core.encodeCalls(calls), "complete": True,
                "input_sha256": digest(prompt), "raw_ids": [50], "finish_reason": "complete_batch"}

    def transcript(self, *, first_error=False, student=None):
        frames = data.trajectory(self.root, self.registry)
        frame = next(frames)
        prompts, records = [], []
        for index in range(len(self.root["turns"])):
            calls = ([{"name": "fixture_unknown_tool", "arguments": {}}]
                     if first_error and index == 0 else frame.resolved["allowed_batches"][0])
            prompts.append(frame.prompt)
            records.append(self.generated(calls, frame.prompt))
            if index < len(self.root["turns"]) - 1:
                frame = frames.send(student["turns"][index]["generation"] if student else records[-1])
        return prompts, records

    def rollout(self, prompts, records, *, student=None, saved=None):
        answers = dict(zip(prompts, records, strict=True))
        return compare.replay_root(self.root, self.registry, generate=lambda prompt: answers[prompt],
                                   verify=lambda raw, prompt: self.assertEqual(raw["input_sha256"], digest(prompt)),
                                   student=student, saved=saved, binding="phase")

    def test_correction_teacher_observes_failed_student_history_without_rewriting_it(self):
        prompts, records = self.transcript(first_error=True)
        student = self.rollout(prompts, records)
        corrected_prompts, corrected_records = self.transcript(student=student)
        correction = self.rollout(corrected_prompts, corrected_records, student=student)
        ordinary_prompts, ordinary_records = self.transcript()
        ordinary = self.rollout(ordinary_prompts, ordinary_records)
        self.assertFalse(student["turns"][0]["admitted"])
        self.assertTrue(correction["turns"][0]["admitted"])
        self.assertEqual(correction["turns"][1]["before_sha256"], student["turns"][1]["before_sha256"])
        self.assertNotEqual(correction["turns"][1]["before_sha256"], ordinary["turns"][1]["before_sha256"])
        cached = self.rollout(corrected_prompts, corrected_records, student=student, saved=correction)
        self.assertEqual(cached, correction)
        changed = deepcopy(correction)
        changed["turns"][0]["admitted"] = False
        with self.assertRaisesRegex(ValueError, "does not reproduce"):
            self.rollout(corrected_prompts, corrected_records, student=student, saved=changed)

    def test_root_admission_keeps_arms_matched_and_preserves_every_rejection(self):
        prompts, records = self.transcript()
        good = self.rollout(prompts, records)
        failed = deepcopy(good)
        failed["turns"][1]["admitted"] = False
        rid = self.root["root_id"]
        inputs = SimpleNamespace(roots=[self.root])
        rejected = compare.paired_roots(inputs, {rid: good}, {rid: failed}, {rid: failed})
        self.assertEqual(rejected["selected_root_ids"], [])
        self.assertEqual(rejected["first_student_error"][rid], 2)
        self.assertEqual(rejected["unadmitted"][0]["correction_failed"], [failed["turns"][1]["case_id"]])
        admitted = compare.paired_roots(inputs, {rid: good}, {rid: good}, {rid: failed})
        self.assertEqual(admitted["selected_root_ids"], [rid])
        self.assertEqual(admitted["admitted_corrections"], 1)
        policy = {"minimum_paired_root_coverage": 0.25, "minimum_workflow_coverage": 0.1}
        compare.require_admission(admitted, policy)
        with self.assertRaisesRegex(ValueError, "coverage is too small"):
            compare.require_admission(rejected, policy)
        sparse = deepcopy(admitted)
        sparse["by_workflow"]["missing_skill"] = {"planned": 20, "admitted": 1}
        with self.assertRaisesRegex(ValueError, "missing_skill"):
            compare.require_admission(sparse, policy)

    def test_scientifically_valid_teacher_target_on_oversized_history_is_not_truncated_into_train(self):
        root = deepcopy(self.root)
        root["turns"][0]["question"] += " Keep the same scientific question." * 12000
        frame = next(data.trajectory(root, self.registry))
        record = self.generated(frame.resolved["allowed_batches"][0], frame.prompt)
        self.assertTrue(data.grade(frame, record, self.registry)["admitted"])
        observed = compare.grade_record(frame, record, self.registry)
        self.assertTrue(observed["answer_state_verified"])
        self.assertFalse(observed["admitted"])
        self.assertFalse(observed["native_bounds"]["eligible"])
        self.assertGreater(observed["native_bounds"]["prompt_tokens"], compare.run.CONTEXT)

    def test_transport_gate_stops_before_training_and_retains_its_counts(self):
        outputs = {"one": {"turns": [{"admitted": False, "generation": {"transport_valid": False}}]}}
        manifest = {"teacher_warmup": {"minimum_transport_rate": 0.9, "minimum_admitted_roots": 1}}
        with self.assertRaisesRegex(ValueError, "Student training has not started"):
            compare.qualify_teacher(outputs, manifest)
        saved = json.loads((self.directory / "teacher-warmup.json").read_text())
        self.assertEqual(saved["valid_native_batches"], 0)
        self.assertEqual(saved["admitted_roots"], 0)

    def test_transport_warmup_reuses_committed_root_replies_in_the_full_phase(self):
        prompts, records = self.transcript()
        answers = dict(zip(prompts, records, strict=True))
        generate = Mock(side_effect=lambda prompt: answers[prompt])
        inputs = SimpleNamespace(roots=[self.root], registry=self.registry)
        first, _ = compare.collect_phase(inputs, {"assets": {}}, "ordinary", {"source": "fixture"},
                                         generate=generate, verify=lambda *args: None, limit=1)
        self.assertFalse((self.directory / "ordinary/complete.json").exists())
        complete, _ = compare.collect_phase(inputs, {"assets": {}}, "ordinary", {"source": "fixture"},
                                            generate=generate, verify=lambda *args: None)
        self.assertEqual(complete, first)
        self.assertTrue((self.directory / "ordinary/complete.json").exists())
        self.assertEqual(generate.call_count, 3)

    def test_training_targets_use_current_student_prefix_and_exact_common_replay(self):
        prompts, records = self.transcript(first_error=True)
        student = self.rollout(prompts, records)
        correction_prompts, correction_records = self.transcript(student=student)
        correction = self.rollout(correction_prompts, correction_records, student=student)
        ordinary_prompts, ordinary_records = self.transcript()
        ordinary = self.rollout(ordinary_prompts, ordinary_records)
        rid = self.root["root_id"]
        inputs = SimpleNamespace(roots=[self.root], registry=self.registry)
        replay = {"case_id": "fixture", "input_suffix": "full suffix", "target": "full target"}
        with patch.object(data, "replay_examples", return_value=iter([(replay, "shared prefix")])):
            targets = list(compare.examples(inputs, {rid: ordinary}, {rid: correction}, {rid: student},
                                            {"selected_root_ids": [rid]}, "correction"))
        self.assertEqual(targets[1]["model_input"], prompts[1])
        self.assertNotEqual(targets[1]["model_input"], ordinary_prompts[1])
        self.assertEqual([row["group"] for row in targets], ["scenario"] * 3 + ["scientific_replay"])
        self.assertEqual(targets[-1]["model_input"], "shared prefixfull suffix")
        self.assertEqual(targets[-1]["target"], "full target")

    def test_compressed_root_journal_recovers_only_a_partial_final_record(self):
        row = {"root_id": "one", "binding": "phase", "turns": [{"raw_text": "λ" * 1000}]}
        packed = compare.envelope(row)
        path = self.directory / "gpu-0.jsonl"
        path.write_text(json.dumps(packed) + '\n{"partial":')
        self.assertEqual(list(compare.journal_rows(path)), [row])
        self.assertEqual(path.read_text().count("\n"), 1)
        damaged = dict(packed, sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "checksum"):
            compare.unpack(damaged)
        with patch.object(compare, "MAX_RECORD_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "compressed|byte limit"):
                compare.unpack(packed)

    def test_teacher_lazy_start_is_serialized_and_offline_verification_loads_no_weights(self):
        created = []
        @contextmanager
        def weights(identity):
            created.append(identity)
            yield 41
        runtime = Mock()
        runtime.__enter__ = Mock(return_value=runtime)
        runtime.__exit__ = Mock(return_value=False)
        runtime.tokenizer = object()
        with patch.object(compare.teacher38, "prepare", return_value={"id": 1}) as prepare, \
                patch.object(compare.teacher38, "weights", side_effect=weights), \
                patch.object(compare.teacher38, "Runtime", return_value=runtime) as factory, \
                patch.object(compare, "reserve"):
            with compare.Teacher({"id": 1}, 42) as teacher:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(teacher.generate, ["a", "b", "c", "d"]))
            self.assertEqual(len(created), 1)
            prepare.assert_called_once()
            factory.assert_called_once_with({"id": 1}, 41, lease_fd=42)
        with patch.object(compare.teacher38, "load_tokenizer", return_value="tokenizer"), \
                patch.object(compare.teacher38, "verify_record") as verify, \
                patch.object(compare.teacher38, "weights") as download:
            with compare.Teacher({"id": 1}, 42) as teacher:
                teacher.verify({"native_text": "saved"}, "prompt")
            download.assert_not_called()
            verify.assert_called_once_with({"native_text": "saved"}, prompt="prompt", identity={"id": 1},
                                           tokenizer="tokenizer")

    def test_completed_dev_refuses_to_launch_a_model_when_evidence_is_missing(self):
        inputs = SimpleNamespace(panel=object())
        manifest = {"assets": {}}
        def replay(panel, path, name, gpu, binding, generate, check):
            generate("missing saved prompt")
        with patch.object(compare.dev_storage, "replay_shard", side_effect=replay), \
                patch.object(compare.diagnose, "student_provider") as provider:
            with self.assertRaisesRegex(ValueError, "no model was launched"):
                compare.evaluate(inputs, manifest, "baseline", {"checkpoint": "fixture"}, cached_only=True)
            provider.assert_not_called()

    def test_one_host_weight_copy_survives_gpu_phase_changes_and_failed_start_is_not_retried(self):
        released = []
        @contextmanager
        def weights(identity):
            try:
                yield 41
            finally:
                released.append(41)
        runtime = Mock()
        runtime.__enter__ = Mock(return_value=runtime)
        runtime.__exit__ = Mock(return_value=False)
        with patch.object(compare.teacher38, "prepare", return_value={"id": 1}) as prepare, \
                patch.object(compare.teacher38, "weights", side_effect=weights), \
                patch.object(compare.teacher38, "Runtime", return_value=runtime) as factory, \
                patch.object(compare, "reserve"):
            with compare.TeacherWeights({"id": 1}) as shared:
                for phase in range(2):
                    with compare.Teacher({"id": 1}, 42, weights=shared) as teacher:
                        teacher.generate("prompt")
                    self.assertEqual(released, [])
                self.assertEqual(factory.call_count, 2)
            self.assertEqual(released, [41])
            prepare.assert_called_once()
        with patch.object(compare.teacher38, "prepare", side_effect=RuntimeError("unavailable")) as prepare:
            with compare.Teacher({"id": 1}, 42) as teacher:
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    teacher.start()
                with self.assertRaisesRegex(ValueError, "already failed"):
                    teacher.start()
            prepare.assert_called_once()


if __name__ == "__main__":
    unittest.main()
