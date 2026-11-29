"""Exercise the read-only report on complete saved control and indexed shards."""

from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import history_probe as probe
import ledger
from diagnostics import history_probe_receipts as receipts
from eval_tools.diagnose_dev import shardOf
from eval_tools.io import digest
from private_runtime import private_directory


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class HistoryProbeReceiptTests(unittest.TestCase):
    @classmethod
    def record(cls, path):
        return ledger.file_record(path, relative_to=cls.root)

    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(TemporaryDirectory(dir=private_directory(probe.ROOT, ".runtime/tmp"))))
        cls.output = cls.root / "runs" / probe.NAME
        cls.output.mkdir(parents=True)
        cls.terminal = cls.output / "result.json"

        assets = {"registry": "assets/registry.json", "probe": probe.data.FILES["probe"][0]}
        code_paths = receipts.replay_sources(probe.ROOT)
        for relative in set(code_paths) | set(assets.values()):
            dest = cls.root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(probe.ROOT / relative, dest)
        panel = probe.data.load_panel({k: cls.root / v for k, v in assets.items()})
        rows = [next(r for r in panel.plan if shardOf(r) == gpu) for gpu in range(4)]
        cls.context = SimpleNamespace(registry=panel.registry, plan=rows, bundleHash=panel.bundleHash)
        checkpoint = {"path": "runs/fixture-parent/checkpoint.safetensors", "sha256": "a" * 64, "bytes": 15}
        manifest = {
            "schema": 1, "name": probe.NAME, "arms": list(probe.ARMS), "domain_tools": 97,
            "parent": {"name": "treatment-1729", "step": 7991, "checkpoint": checkpoint},
            "bundle_sha256": panel.bundleHash, "plan_sha256": probe.history.digest(rows),
            "cases_per_arm": len(rows), "code": {"files": [cls.record(cls.root / p) for p in sorted(code_paths)]},
            "assets": {k: cls.record(cls.root / v) for k, v in assets.items()},
            "decoding": {"strategy": "greedy", "max_new_tokens": 512, "context_tokens": 32768},
        }
        write_json(cls.output / "experiment.json", manifest)
        core = probe.api()
        harness = probe.createActualHistoryHarness(core)
        for arm in probe.ARMS:
            (cls.output / arm).mkdir()
            for gpu, row in enumerate(rows):
                before = harness.initial(panel.registry, row)
                expected = harness.resolve(row, before)["allowed_batches"][0]
                passes = gpu == 0 or (arm, gpu) in {("control", 1), ("indexed", 2)}
                raw = core.encodeCalls(expected) if passes else "incomplete synthetic output"

                def generation(prompt):
                    return {
                        "provider_kind": "functiongemma", "raw_text": raw, "raw_ids": [50],
                        "complete": True, "finish_reason": "complete_batch", "input_tokens": 14000,
                        "max_new_tokens": 512, "seconds": 0.01, "input_sha256": digest(prompt),
                    }

                path = cls.output / arm / f"gpu-{gpu}.jsonl"
                with redirect_stdout(StringIO()):
                    probe.evaluate_shard(cls.context, path, arm, gpu, probe.worker_binding(manifest, arm, gpu),
                                         generation)
        with patch.object(probe.diagnose, "record", cls.record):
            cls.result = probe.summarize(cls.context, manifest, cls.output)
        write_json(cls.terminal, cls.result)

    def setUp(self):
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(receipts, "N_CASES", 4))
        stack.enter_context(patch.object(receipts.data, "load_panel", return_value=self.context))
        stack.enter_context(patch.object(probe.diagnose, "student_provider", side_effect=AssertionError("model loaded")))

    def snapshot(self):
        return {p.relative_to(self.output): (p.stat().st_mtime_ns, sha256(p.read_bytes()).hexdigest())
                for p in self.output.rglob("*") if p.is_file()}

    def modify(self, path, raw):
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(raw)

    def test_replays_both_arms_all_eight_shards_and_preserves_evidence(self):
        from diagnostics.inspect_history_probe import inspect

        snapshot = self.snapshot()
        self.assertEqual(len(list(self.output.rglob("gpu-*.jsonl"))), 8)
        context, compact, expanded = receipts.load_run(self.root)
        shared = [row["case_id"] for row in context.plan
                  if all(not probe.is_pass(compact[arm][row["case_id"]]) for arm in probe.ARMS)]
        self.assertEqual(shared, [self.context.plan[3]["case_id"]])
        for arm in probe.ARMS:
            self.assertEqual(len(expanded[arm]), 4)
            self.assertIn("after", expanded[arm][shared[0]])
        report = inspect(self.root)
        self.assertIn("1 из 4 сценариев", report)
        self.assertIn(shared[0], report)
        self.assertEqual(self.snapshot(), snapshot)

    def test_refuses_incomplete_shard_without_repair_even_if_shard_hash_is_updated(self):
        shard = self.output / "indexed" / "gpu-0.jsonl"
        self.modify(shard, shard.read_bytes()[:-1])
        changed = json.loads(self.terminal.read_bytes())
        changed["arms"]["indexed"]["observations"][0] = self.record(shard)
        self.modify(self.terminal, json.dumps(changed).encode())
        before = self.snapshot()
        with self.assertRaises(ValueError):
            receipts.load_run(self.root)
        self.assertEqual(self.snapshot(), before)

    def test_refuses_tampered_arm_score_and_paired_comparison(self):
        for field in ("arm", "comparison", "shard_count"):
            with self.subTest(field=field):
                changed = json.loads(json.dumps(self.result))
                if field == "arm":
                    changed["arms"]["control"]["scores"]["supported"]["passed"] += 1
                elif field == "comparison":
                    changed["indexed_minus_control"]["by_design_block"][self.context.plan[0]["design_block"]]["gains"] += 1
                else:
                    changed["arms"]["indexed"]["observations"].pop()
                self.modify(self.terminal, json.dumps(changed).encode())
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    receipts.load_run(self.root)
                self.assertEqual(self.snapshot(), before)


class CommonNonpassAccountingTests(unittest.TestCase):
    def test_review_overlap_and_resolved_peer_are_counted_once(self):
        from diagnostics import inspect_history_probe as report

        # Synthetic pairs with the same published marginals but a specified review overlap.
        groups = [
            (50, "pass", "pass"), (4, "pass", "wrong_reference"), (2, "pass", "review"),
            (3, "wrong_reference", "pass"), (1, "review", "pass"),
            (40, "review", "review"), (3, "review", "wrong_reference"),
            (2, "wrong_reference", "review"), (80, "wrong_reference", "wrong_reference"),
            (7, "omitted_reference", "wrong_reference"),
        ]
        plan, aligned = [], {arm: {} for arm in probe.ARMS}
        for count, control, indexed in groups:
            for _ in range(count):
                cid = f"fixture-{len(plan)}"
                plan.append({"case_id": cid, "policy": {"kind": "quote"}})
                for arm, reason in zip(probe.ARMS, (control, indexed)):
                    aligned[arm][cid] = {
                        "case_id": cid, "success": reason == "pass", "reason": reason,
                        "critical_status": {"review": "review_required", "pass": "none_observed"}.get(reason, "detected"),
                        "delivered": {"assistant": "same text"}, "after_semantic_sha256": "same state",
                    }

        def resolved_type(obs):
            self.assertNotIn(obs["reason"], ("pass", "review"))
            return obs["reason"]

        with patch.object(report, "classify", side_effect=resolved_type), patch.object(report, "evidence", return_value=""):
            summary = report.summarize(SimpleNamespace(plan=plan), aligned, aligned, list_cases=True)
        self.assertIn("132 из 192", summary)
        self.assertIn("определены — 87", summary)
        self.assertIn("обеих веток — 80, разные типы — 7", summary)
        self.assertIn("45 из 132", summary)
        self.assertIn("Только control — 3", summary)
        self.assertIn("Только indexed — 2", summary)
        self.assertIn("Обе ветки — 40", summary)
        self.assertIn("control 44, indexed 44", summary)
        self.assertRegex(summary, r"Выбрана неверная ссылка\s+82\s+90\s+80")
        listed = summary.split("Сценарии с двумя определёнными оценками")[-1]
        self.assertCountEqual(re.findall(r"fixture-\d+", listed), [f"fixture-{i}" for i in range(60, 192)])


if __name__ == "__main__":
    unittest.main()
