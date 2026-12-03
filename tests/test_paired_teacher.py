import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import paired_teacher as pair
import qwen_transport
from diagnostics.paired_teacher_cases import PairedCase
from private_runtime import private_directory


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


if __name__ == "__main__":
    unittest.main()
