import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import scenario_status as status
from private_runtime import private_directory


class ScenarioStatusTests(unittest.TestCase):
    def setUp(self):
        private_tmp = private_directory(status.sc.ROOT, ".runtime/tmp")
        self.root = Path(self.enterContext(TemporaryDirectory(dir=private_tmp))) / "run"

    def journal(self, name, rows, partial=b""):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows) + partial)
        return path

    def report(self):
        return "\n".join(status.progress(self.root))

    def test_absence_and_partial_rollout_do_not_create_or_repair_files(self):
        self.assertIn("No saved", self.report())
        self.assertFalse(self.root.exists())
        path = self.journal("rollouts/gpu-1.jsonl", [{"rows": [{"case_id": "c1"}, {"case_id": "c2"}]}], b'{"rows":')
        original = path.read_bytes()
        self.assertIn("2/8088", self.report())
        self.assertEqual(original, path.read_bytes())
        self.assertFalse((self.root / "result.json").exists())

    def test_training_failure_keeps_last_measured_update(self):
        arm = f"jobs/{status.sc.NAME}-new/events.jsonl"
        def event(kind, **details):
            return {"event": kind, "stage": "train", "time": "2026-12-01T04:05:06Z", "details": details}
        self.journal(arm, [event("update", step=8001), event("failed", message="Quota exceeded")], b"{")
        text = self.report()
        for field in ("8001", "10/4044", "failed", "04:05:06", "Quota exceeded"):
            self.assertIn(field, text)
        self.assertNotIn("COMPLETE", text)

    def test_dev_combines_four_shards_and_keeps_model_denominators(self):
        for gpu in range(4):
            self.journal(f"eval/parent/gpu-{gpu}.jsonl", [{"case_id": str(gpu)}], b'{')
        self.journal("eval/weekly-full/gpu-3.jsonl", [{"case_id": "example"}])
        text = self.report()
        for field in ("parent: 4/3712", "weekly-full: 1/3712", "new: 0/3712"):
            self.assertIn(field, text)
        self.assertNotIn("COMPLETE", text)

    def test_complete_is_printed_only_after_saved_report_verifies(self):
        self.journal("experiment.json", [{"protocol": "fixture"}])
        result = self.journal("result.json", [{"status": "complete"}])
        panel, report = object(), object()
        with (patch.object(status.sc, "OUTPUT", self.root),
              patch.object(status.sc.scenario_dev, "load_panel", return_value=panel),
              patch.object(status.sc, "completed_report", return_value=report) as verify,
              patch.object(status.sc, "show") as show):
            output = StringIO()
            with redirect_stdout(output):
                status.main()
            verify.assert_called_once_with(result, {"protocol": "fixture"}, panel)
            show.assert_called_once_with(report)
            self.assertIn("COMPLETE", output.getvalue())
            output = StringIO()
            verify.side_effect = ValueError("Mismatch")
            with redirect_stdout(output), self.assertRaisesRegex(ValueError, "Mismatch"):
                status.main()
            self.assertNotIn("COMPLETE", output.getvalue())
