"""Read fixed-prefix diagnostic receipts without invoking a model."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import history
import ledger
from diagnostics import inspect_history_prompt_abc as report
from diagnostics.inspect_history_prompt_abc import select_cases, verify_shard
from eval_tools.diagnose_dev import shardOf
from eval_tools.io import digest, records
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from history_prompt_abc import ARMS, GPUS, NAME, ROOT, contrast, evaluate_shard, fixed_input, open_panel
from private_runtime import private_directory
from source_provenance import runtime_sources


class PromptCaseSelectionTests(unittest.TestCase):
    def test_loss_and_new_critical_overlap_is_included_once(self):
        passed = dict(success=True, critical_status="none_observed")
        failed = dict(success=False, critical_status="none_observed")
        critical = dict(success=False, critical_status="detected")
        review = dict(success=False, critical_status="review_required")
        control = {"both": passed, "loss": passed, "new_critical": review, "old_critical": critical, "gain": failed}
        indexed = {"both": critical, "loss": review, "new_critical": critical, "old_critical": critical, "gain": passed}
        self.assertCountEqual(
            select_cases(control, indexed),
            [("both", True, True), ("loss", True, False), ("new_critical", False, True)],
        )


class PromptReceiptReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = open_panel({
            "registry": ROOT / "assets/registry.json",
            "history_dev": ROOT / "assets/actual-history-v3-dev.json",
        })
        cls.gpu = shardOf(panel.plan[0])
        chosen = [row for row in panel.plan if shardOf(row) == cls.gpu][:3]
        cls.context = SimpleNamespace(registry=panel.registry, plan=chosen, bundleHash=panel.bundleHash)
        cls.manifest = dict(schema=1, arms=list(ARMS), bundle_sha256=panel.bundleHash,
                            plan_sha256=history.digest(chosen), panel="fixed_prefix", cases_per_arm=len(chosen),
                            decoding=dict(strategy="greedy", context_tokens=32768, max_new_tokens=512))
        cls.core = api()
        cls.harness = createActualHistoryHarness(cls.core)

    def setUp(self):
        scratch = private_directory(ROOT, ".runtime/tmp")
        self.directory = Path(self.enterContext(TemporaryDirectory(dir=scratch)))
        self.path = self.directory / f"gpu-{self.gpu}.jsonl"
        self.arm = "indexed"
        binding = history.digest(dict(manifest=self.manifest, arm=self.arm, gpu=self.gpu))
        raw = iter([
            self.core.encodeCalls(fixed_input(self.context, self.harness, row)[1]["allowed_batches"][0])
            for row in self.context.plan
        ])

        def generate(prompt):
            return dict(provider_kind="functiongemma", raw_text=next(raw), raw_ids=[50], complete=True,
                        finish_reason="complete_batch", input_tokens=13000, max_new_tokens=512,
                        seconds=0.01, input_sha256=digest(prompt))

        with redirect_stdout(StringIO()):
            evaluate_shard(self.context, self.path, self.arm, self.gpu, binding, generate)

    def verify(self, *, manifest=None):
        before = self.path.read_bytes(), self.path.stat().st_mtime_ns, sorted(self.directory.iterdir())
        try:
            return verify_shard(self.context, self.path, self.manifest if manifest is None else manifest,
                                self.arm, self.gpu, self.core, self.harness)
        finally:
            self.assertEqual(
                (self.path.read_bytes(), self.path.stat().st_mtime_ns, sorted(self.directory.iterdir())), before
            )

    def test_valid_receipts_replay_in_frozen_order_without_mutation(self):
        compact, full = self.verify()
        self.assertEqual(list(full), [row["case_id"] for row in self.context.plan])
        self.assertEqual(list(compact.values()), list(records(self.path)))
        for row in full.values():
            self.assertIs(row["success"], True)
            self.assertIn("before", row)
            self.assertIn("after", row)

    def test_changed_manifest_worker_binding_is_rejected_without_mutation(self):
        with self.assertRaises(ValueError):
            self.verify(manifest=dict(self.manifest, primary="another experiment"))

    def test_changed_receipt_is_rejected_without_mutation(self):
        saved = list(records(self.path))
        saved[0]["before_sha256"] = "a" * 64
        self.path.write_text("".join(json.dumps(row) + "\n" for row in saved), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.verify()

    def test_incomplete_tail_is_rejected_without_truncation(self):
        with self.path.open("ab") as stream:
            stream.write(b'{"incomplete"')
        with self.assertRaises(ValueError):
            self.verify()

    def test_report_verifies_all_arms_and_explains_one_overlapping_case(self):
        root = self.directory / "checkout"
        output = root / "runs" / NAME
        output.mkdir(parents=True)
        sources = {*runtime_sources(ROOT), "history_prompt_abc.py", "history_prompt_formats.py"}
        for relative in sources | set(report.ASSETS.values()):
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(ROOT / relative, destination)

        def record(path):
            return ledger.file_record(path, relative_to=root)

        checkpoint = {"path": "runs/parent/checkpoint.safetensors", "bytes": 1, "sha256": "a" * 64}
        manifest = dict(self.manifest, parent={"step": 7991, "checkpoint": checkpoint}, domain_tools=97,
                        code=ledger.code_record(root, sorted(sources)),
                        assets={name: record(root / path) for name, path in report.ASSETS.items()})
        authored = [
            self.core.encodeCalls(fixed_input(self.context, self.harness, row)[1]["allowed_batches"][0])
            for row in self.context.plan
        ]
        decline = self.core.encodeCalls([{"name": "decline_request", "arguments": {}}])
        rows, arms = {}, {}
        for arm in ARMS:
            target = output / arm
            target.mkdir()
            plans = iter([decline, *authored[1:]] if arm == "indexed" else authored)

            def generate(prompt):
                return dict(provider_kind="functiongemma", raw_text=next(plans), raw_ids=[50], complete=True,
                            finish_reason="complete_batch", input_tokens=13000, max_new_tokens=512,
                            seconds=0.01, input_sha256=digest(prompt))

            paths = [target / f"gpu-{gpu}.jsonl" for gpu in range(GPUS)]
            for gpu, path in enumerate(paths):
                binding = history.digest({"manifest": manifest, "arm": arm, "gpu": gpu})
                with redirect_stdout(StringIO()):
                    evaluate_shard(self.context, path, arm, gpu, binding, generate)
            rows[arm] = {item["case_id"]: item for path in paths for item in records(path)}
            arms[arm] = {"observations": [record(path) for path in paths],
                         "scores": self.harness.summarize(self.context.plan, rows[arm].values())}
        result = {
            "status": "complete", "step": 7991, "optimizer_updates": 0, "checkpoint": checkpoint,
            "manifest_sha256": history.digest(manifest), "arms": arms,
            "comparisons": {"indexed_minus_control": contrast(rows["control"], rows["indexed"])},
        }
        (output / "experiment.json").write_text(json.dumps(manifest), encoding="utf-8")
        (output / "result.json").write_text(json.dumps(result), encoding="utf-8")
        with patch.object(report, "open_panel", return_value=self.context), patch.object(report, "N_CASES", 3):
            rendered = report.inspect(root)
            self.assertIn("1 losses, 1 new automatic critical flags, 1 overlap (1 distinct cases)", rendered)
            self.assertIn("critical/omitted_reference", rendered)
            self.assertIn("Closest frozen calls", rendered)
            shard = output / "indexed" / f"gpu-{self.gpu}.jsonl"
            with shard.open("ab") as stream:
                stream.write(b"{}\n")
            with self.assertRaisesRegex(ValueError, "Saved path or size mismatch"):
                report.inspect(root)


if __name__ == "__main__":
    unittest.main()
