import json
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import paired_teacher as pair
import qwen_transport
from diagnostics.paired_teacher_cases import PairedCase
from private_runtime import private_directory
from source_provenance import archived_record


class FixtureTokenizer:
    pieces = {3: "invalid", 151645: "<|im_end|>"}

    def apply_chat_template(self, messages, **options):
        return json.dumps(messages, sort_keys=True)

    def __call__(self, rendered, **options):
        return {"input_ids": [1, 2]}

    def decode(self, tokens, **options):
        return "".join(self.pieces[token] for token in tokens)

    def __len__(self):
        return 151646


class PairedTeacherIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = pair.scenario.scenario_dev.load_panel()

    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory(dir=private_directory(pair.ROOT, ".runtime/tmp"))))
        self.enterContext(patch.object(pair, "OUTPUT", self.out))
        first = next(r for r in self.full.plan if r["cohort"] == "supported")
        planned = [r for r in self.full.plan if r["dialogue_id"] == first["dialogue_id"]]
        self.panel = SimpleNamespace(plan=planned, registry=self.full.registry, bundleHash=self.full.bundleHash)
        self.gpu = pair.scenario.shardOf(first, 4)
        self.tokenizer = FixtureTokenizer()
        self.cases = self.make_student_cases()
        self.source = {"fixture": True}
        self.enterContext(patch.object(pair.cases, "iter_shard",
                                      side_effect=lambda p, s, gpu: iter(self.cases if gpu == self.gpu else [])))

    def make_student_cases(self):
        core = pair.scenario.api()
        harness = pair.scenario.scenario_dev.make_harness(core)
        state = harness.initial(self.panel.registry, self.panel.plan[0])
        cases = []
        for row in self.panel.plan:
            resolved = harness.resolve(row, state)
            prompt = pair.scenario.renderPrompt(self.panel.registry, core, state, resolved["question"])
            raw = core.encodeCalls(resolved["allowed_batches"][0])
            student = pair.scenario.full_observation(self.panel, harness, row, state, resolved, prompt,
                                                       {"raw_text": raw, "complete": True})
            cases.append(PairedCase(row, state, resolved, prompt, student))
            state = student["after"]
        return cases

    def generate(self, prompt):
        rendered = qwen_transport.render_prompt(self.tokenizer, prompt)
        raw = {"provider": "qwen3-4b-hermes", "model_id": pair.teacher.MODEL_ID, "revision": pair.teacher.REVISION,
               "transport_revision": qwen_transport.REVISION, "reference_fingerprint": pair.teacher.expected_receipt()["fingerprint"],
               "raw_token_ids": [3, 151645], "raw_text": self.tokenizer.decode([3, 151645]), "input_tokens": 2,
               "generated_tokens": 2, "max_new_tokens": 2048, "finish_reason": "eos",
               "eos_token_id": 151645, "eos_token_text": "<|im_end|>",
               "input_sha256": pair.digest(prompt), "rendered_prompt_sha256": pair.digest(rendered),
               "seconds": .01, "peak_allocated_bytes": 4}
        return {**raw, **qwen_transport.convert_generation(raw)}

    def test_interruption_resumes_on_student_history_and_caches_complete_reports(self):
        n = len(self.cases)
        metrics = {"supported": {"planned": n, "passed": n}, "primary": {"planned": 1, "passed": 1},
                   "outside_scope": {"planned": 0, "passed": 0}, "critical_detected": 0, "critical_review_required": 0}
        manifest = {"protocol": {"source": {"scores": metrics}}}
        path, receipt = pair.shard_paths(self.gpu)
        binding = pair.shard_binding(manifest, self.gpu)
        def interrupt(prompt):
            if prompt != self.cases[0].prompt:
                raise OSError("interrupted")
            return self.generate(prompt)
        with self.assertRaisesRegex(OSError, "interrupted"):
            pair.evaluate_shard(self.panel, self.source, self.gpu, path, self.tokenizer, interrupt, binding)
        first = path.read_bytes()
        with path.open("ab") as stream:
            stream.write(b'{"truncated":')
        prompts = []
        def resume(prompt):
            prompts.append(prompt)
            return self.generate(prompt)
        proof = pair.evaluate_shard(self.panel, self.source, self.gpu, path, self.tokenizer, resume, binding)
        pair.diagnose.immutable(receipt, proof)
        self.assertTrue(path.read_bytes().startswith(first))
        self.assertEqual(prompts, [c.prompt for c in self.cases[1:]])
        for gpu in set(range(4)) - {self.gpu}:
            journal, receipt = pair.shard_paths(gpu)
            proof = pair.evaluate_shard(self.panel, self.source, gpu, journal, self.tokenizer, self.fail,
                                        pair.shard_binding(manifest, gpu))
            pair.diagnose.immutable(receipt, proof)
        with patch.object(pair.teacher, "Runtime", side_effect=self.fail):
            result = pair.collect(manifest, self.panel)
        group = result["comparison"]["all_turns"]
        self.assertEqual(group["losses"], len(self.cases))
        self.assertEqual(group["models"]["qwen"]["passed"], 0)
        path.write_bytes(path.read_bytes().replace(b"invalid", b"changed", 1))
        with self.assertRaisesRegex(ValueError, "shard.*changed"):
            pair.collect(manifest, self.panel)

    def test_modified_token_record_fails_before_new_generation(self):
        path, _ = pair.shard_paths(self.gpu)
        pair.evaluate_shard(self.panel, self.source, self.gpu, path, self.tokenizer, self.generate, "binding")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        rows[0]["generation"]["input_sha256"] = "0" * 64
        path.write_text(json.dumps(rows[0]) + "\n")
        with self.assertRaises(ValueError):
            pair.evaluate_shard(self.panel, self.source, self.gpu, path, self.tokenizer, self.fail, "binding")

    def test_completed_report_cannot_download_or_generate_on_a_repeat(self):
        recipe = {"source": self.source}
        manifest = {"protocol": recipe, "hardware": {}, "dependencies": {}}
        result = {"status": "complete", "comparison": {}}
        pair.diagnose.immutable(self.out / "experiment.json", manifest)
        pair.diagnose.immutable(self.out / "result.json", result)
        with (patch.object(pair.cases, "load_source", return_value=(self.panel, self.source)),
              patch.object(pair, "protocol", return_value=recipe), patch.object(pair, "RUNS", self.out),
              patch.object(pair, "collect", return_value=result) as collect, patch.object(pair.report, "print_summary"),
              patch.object(pair.teacher, "open_weights", side_effect=self.fail),
              patch.object(pair.teacher, "prepare_reference", side_effect=self.fail),
              patch.object(pair.run, "four_gpu_identity", side_effect=self.fail)):
            pair.execute()
            collect.assert_called_once_with(manifest, self.panel)

    def published_manifest(self):
        recipe = pair.protocol(self.full, self.source)
        old_recipe = {**recipe, "files": [
            archived_record(pair.ROOT, pair.FIRST_COMMIT, row["path"])
            if row["path"] in ("paired_teacher.py", "diagnostics/paired_qwen_runtime.py") else row
            for row in recipe["files"]
        ]}
        impl = {"git_commit": pair.FIRST_COMMIT, "dirty": False,
                "files": [row for row in old_recipe["files"] if row["path"] == "paired_teacher.py"]}
        previous = {"protocol": old_recipe, "hardware": {"devices": [0, 1, 2, 3]},
                    "dependencies": {"gguf": "0.17.1"}, "implementation": impl}
        pair.diagnose.immutable(self.out / "experiment.json", previous)
        return recipe, previous

    def test_published_startup_failure_forks_only_its_manifest(self):
        recipe, previous = self.published_manifest()
        original_path = self.out / "experiment.json"
        original_bytes = original_path.read_bytes()
        journal, _ = pair.shard_paths(2)
        journal.touch()
        with patch.object(pair.teacher, "check_weight_storage") as check:
            current = pair.select_manifest(recipe, completed=False)
            self.assertEqual(current["original_manifest_sha256"], pair.digest(previous))
            self.assertEqual(current["protocol"], recipe)
            self.assertEqual(pair.diagnose.read(self.out / pair.MEMFD_MANIFEST), current)
            journal.write_bytes(b'{"new_revision":true}\n')
            self.assertEqual(pair.select_manifest(recipe, completed=False), current)
            check.assert_called_once_with()
        self.assertEqual(original_path.read_bytes(), original_bytes)

    def test_preexisting_teacher_answers_are_verified_or_left_to_original_revision(self):
        recipe, previous = self.published_manifest()
        for evidence in pair.shard_paths(3):
            with self.subTest(path=evidence.name):
                evidence.write_bytes(b"partial")
                with self.assertRaisesRegex(ValueError, "already has evidence"):
                    pair.select_manifest(recipe, completed=False)
                self.assertEqual(evidence.read_bytes(), b"partial")
                evidence.unlink()
        with patch.object(pair.teacher, "check_weight_storage", side_effect=self.fail):
            self.assertEqual(pair.select_manifest(recipe, completed=True), previous)
        self.assertFalse((self.out / pair.MEMFD_MANIFEST).exists())
        changed = deepcopy(recipe)
        changed["source"] = {"other": True}
        with self.assertRaisesRegex(ValueError, "inputs or implementation changed"):
            pair.select_manifest(changed, completed=False)

    def test_storage_failure_leaves_manifest_unpublished(self):
        recipe = {"source": self.source}
        with patch.object(pair.teacher, "check_weight_storage", side_effect=RuntimeError("storage unavailable")):
            with self.assertRaisesRegex(RuntimeError, "storage unavailable"):
                pair.select_manifest(recipe, completed=False)
            self.assertFalse((self.out / "experiment.json").exists())
            recipe, _ = self.published_manifest()
            with self.assertRaisesRegex(RuntimeError, "storage unavailable"):
                pair.select_manifest(recipe, completed=False)
            self.assertFalse((self.out / pair.MEMFD_MANIFEST).exists())

    def test_eta_on_resume_uses_only_intervals_between_newly_saved_answers(self):
        rows = [dict(self.cases[0].row, case_id=str(index)) for index in range(75)]
        panel = SimpleNamespace(plan=rows)
        cases = [SimpleNamespace(row=row, prompt="fixture") for row in rows]
        path = self.out / "eta.jsonl"
        def compact(panel, harness, case, generation, tokenizer, binding):
            return {"case_id": case.row["case_id"], "generation": generation, "binding": binding}
        with path.open("w") as stream:
            for case in cases[:25]:
                stream.write(json.dumps(compact(None, None, case, {}, None, "bound")) + "\n")
        output = StringIO()
        with (patch.object(pair.cases, "iter_shard", return_value=iter(cases)),
              patch.object(pair.scenario, "shardOf", return_value=0),
              patch.object(pair, "score_case", side_effect=compact),
              patch.object(pair, "monotonic", side_effect=[1000., 1000. + 24 * 72, 1000. + 49 * 72]),
              patch("sys.stdout", output)):
            pair.evaluate_shard(panel, {}, 0, path, None, lambda prompt: {}, "bound")
        self.assertIn("DEV 50/75 (~0.5 h left on this GPU)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
