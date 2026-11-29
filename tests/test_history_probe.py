"""Exercise fresh paired scoring, resume and GPU-worker failures using CPU fixtures."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import history_probe as probe
from eval_tools.diagnose_dev import shardOf
from eval_tools.io import digest
from evaluation import api
from evaluation.actual_history import createActualHistoryHarness
from history_prompt_abc import fixed_input
from private_runtime import private_directory


class FreshProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = probe.assets_for_probe(True)
        cls.context = probe.data.load_panel({k: v[0] for k, v in assets.items()})

    def test_paired_probability_includes_ties_and_works_in_both_directions(self):
        self.assertEqual(probe.paired_probability(0, 0), 1)
        self.assertEqual(probe.paired_probability(5, 5), 1)
        self.assertEqual(probe.paired_probability(0, 6), 0.03125)
        self.assertEqual(probe.paired_probability(6, 0), 0.03125)

    def test_zero_discordances_keep_positive_uncertainty(self):
        lo, hi = probe.conservative_paired_interval(0, 0, 64)
        self.assertAlmostEqual(hi, 1 - (0.05 / 4) ** (1 / 64))
        self.assertAlmostEqual(lo, -hi)
        a = probe.conservative_paired_interval(1, 10, 64)
        b = probe.conservative_paired_interval(10, 1, 64)
        self.assertAlmostEqual(a[0], -b[1])
        self.assertAlmostEqual(a[1], -b[0])

    def test_each_shard_resumes_and_paired_report_checks_worker_and_case_identity(self):
        by_gpu = {shardOf(row): row for row in self.context.plan}
        self.assertEqual(set(by_gpu), set(range(probe.GPUS)))
        plan = list(by_gpu.values())
        ctx = SimpleNamespace(registry=self.context.registry, plan=plan, bundleHash=self.context.bundleHash)
        directory = Path(self.enterContext(TemporaryDirectory(dir=private_directory(probe.ROOT, ".runtime/tmp"))))
        manifest = {"parent": {"checkpoint": {"fixture": True}}}
        core = api()
        harness = createActualHistoryHarness(core)
        with redirect_stdout(StringIO()):
            for arm in probe.ARMS:
                (directory / arm).mkdir()
                for gpu, row in by_gpu.items():
                    _, resolved = fixed_input(ctx, harness, row)
                    text = core.encodeCalls(resolved["allowed_batches"][0])
                    def generate(prompt):
                        return {
                            "provider_kind": "functiongemma", "raw_text": text, "raw_ids": [50], "complete": True,
                            "finish_reason": "complete_batch", "input_tokens": 12000, "max_new_tokens": 512,
                            "seconds": 0.01, "input_sha256": digest(prompt),
                        }
                    shard = directory / arm / f"gpu-{gpu}.jsonl"
                    binding = probe.worker_binding(manifest, arm, gpu)
                    probe.evaluate_shard(ctx, shard, arm, gpu, binding, generate)
                    expected = shard.read_bytes()
                    with shard.open("ab") as stream:
                        stream.write(b'{"partial":')
                    probe.evaluate_shard(ctx, shard, arm, gpu, binding, self.fail)
                    self.assertEqual(shard.read_bytes(), expected)
            result = probe.summarize(ctx, manifest, directory)
        self.assertEqual(result["arms"]["indexed"]["scores"]["supported"]["passed"], 4)
        self.assertEqual(result["indexed_minus_control"]["exact_two_sided_mcnemar_p"], 1.0)
        self.assertEqual(result["indexed_minus_control"]["net_bounds_with_unresolved"], [0, 0])
        blocks = result["indexed_minus_control"]["by_design_block"].values()
        self.assertEqual(sum(b["cases"] for b in blocks), 4)
        self.assertTrue(all(b["gains"] == b["losses"] == 0 for b in blocks))
        self.assertFalse(result["release_ready"])
        with self.assertRaisesRegex(ValueError, "binding"):
            probe.summarize(ctx, {"parent": {"checkpoint": {"fixture": False}}}, directory)
        with self.assertRaisesRegex(ValueError, "distinct"):
            probe.summarize(SimpleNamespace(plan=plan * 2), manifest, directory)

    def test_failed_worker_blocks_terminal_report_and_all_children_are_reaped(self):
        processes = [Mock() for _ in range(4)]
        for child, code in zip(processes, [None, 1, 0, None], strict=True):
            child.poll.return_value = code
        with patch.object(probe.subprocess, "Popen", side_effect=processes) as spawn:
            with self.assertRaisesRegex(RuntimeError, "Repeat the same command"):
                probe.launch("control", 25)
        self.assertEqual(spawn.call_count, 4)
        for gpu, (call, child) in enumerate(zip(spawn.call_args_list, processes, strict=True)):
            self.assertEqual(call.args[0][4:7], ["control", str(gpu), "25"])
            self.assertEqual(call.kwargs["pass_fds"][0], 25)
            child.wait.assert_called_once_with(timeout=5)


if __name__ == "__main__":
    unittest.main()
