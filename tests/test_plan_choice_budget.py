import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from diagnostics import plan_choice_budget as budget
from private_runtime import private_directory


class PlanChoiceBudgetTest(unittest.TestCase):
    def test_completed_pilot_is_charged_once_and_idle_gap_excluded(self):
        tmp = tempfile.TemporaryDirectory(dir=private_directory(budget.ROOT, ".runtime/tmp"))
        with tmp as name:
            path = Path(name)
            self.assertEqual(budget.pilot_charge(path, 5000), 0)
            for filename, stamp in (("experiment.json", 100), ("result.json", 1000)):
                entry = path / filename
                entry.write_text("{}")
                os.utime(entry, (stamp, stamp))
            charge = budget.pilot_charge(path, 5000)
            self.assertEqual(charge, 900 + budget.PILOT_STARTUP_ALLOWANCE)
            record = budget.budget_record(5, 5000, charge)
            self.assertEqual(record["end"] - 5000 + charge, 5 * 3600)
            self.assertEqual(record["end"] - record["compute_end"], budget.REPORT_ALLOWANCE)
            budget.ledger.publish_json(path / "budget.json", record)
            self.assertEqual(budget.checked_budget(path / "budget.json", 5), record)
            with self.assertRaisesRegex(ValueError, "original"):
                budget.checked_budget(path / "budget.json", 4)

    def test_no_compute_after_deadline_and_child_is_wall_time_limited(self):
        entry = budget.ROOT / "plan_choice_expanded.py"
        with patch.object(budget.time, "time", return_value=5000), patch.object(budget.subprocess, "run") as run:
            self.assertEqual(budget.run_until(entry, "--compute-to-deadline", 4999), 124)
            run.assert_not_called()
            run.side_effect = subprocess.TimeoutExpired("worker", 7)
            self.assertEqual(budget.run_until(entry, "--compute-to-deadline", 5007), 124)
            self.assertEqual(run.call_args.kwargs["timeout"], 7)
        exhausted = budget.budget_record(1, 5000, 3601)
        self.assertEqual((exhausted["compute_end"], exhausted["end"]), (5000, 5000))
        with self.assertRaises(ValueError):
            budget.budget_record(10, 5000, 0)

    def test_worker_arms_kernel_timer_with_the_remaining_allocation(self):
        record = {"compute_end": 1100}
        with (patch.object(budget, "effective_budget", return_value=record),
              patch.object(budget.time, "time", return_value=1050),
              patch.object(budget.signal, "signal") as install,
              patch.object(budget.signal, "setitimer") as timer):
            budget.arm_compute_timer()
            install.assert_called_once_with(budget.signal.SIGALRM, budget.signal.SIG_DFL)
            timer.assert_called_once_with(budget.signal.ITIMER_REAL, 50)

    def test_supervisor_reports_after_cutoff_and_preserves_deadline(self):
        import plan_choice
        import plan_choice_expanded as expanded

        with tempfile.TemporaryDirectory(dir=private_directory(budget.ROOT, ".runtime/tmp")) as tmp:
            root = Path(tmp)
            output = root / "runs" / "expanded"
            with (patch.object(budget, "ROOT", root), patch.object(expanded, "OUTPUT", output),
                  patch.object(plan_choice, "OUTPUT", root / "runs" / "pilot"),
                  patch.object(budget.time, "time", return_value=1000),
                  patch.object(budget, "run_until", side_effect=[124, 0]) as launched,
                  patch("builtins.print")):
                budget.run_with_budget(5)
                record = budget.checked_budget(output / "time-budget.json", 5)
                self.assertEqual([call.args[1:] for call in launched.call_args_list],
                                 [("--compute-to-deadline", record["compute_end"]), ("--report", record["end"])])
            with (patch.object(budget, "ROOT", root), patch.object(expanded, "OUTPUT", output),
                  patch.object(budget.time, "time", return_value=record["compute_end"] + 1),
                  patch.object(budget, "run_until", return_value=0) as launched, patch("builtins.print")):
                budget.run_with_budget(5)
                self.assertEqual(launched.call_args.args[1:], ("--report", record["end"]))

    def test_extend_a_saved_budget_without_resetting_start_or_charging_pilot_again(self):
        import plan_choice_expanded as expanded

        with tempfile.TemporaryDirectory(dir=private_directory(budget.ROOT, ".runtime/tmp")) as tmp:
            root = Path(tmp)
            output = private_directory(root, "runs/expanded")
            first = output / "time-budget.json"
            original = budget.budget_record(5, 1000, 1500)
            budget.ledger.publish_json(first, original)
            original_bytes = first.read_bytes()
            with (patch.object(budget, "ROOT", root), patch.object(expanded, "OUTPUT", output),
                  patch.object(budget.time, "time", return_value=original["end"] + 200),
                  patch.object(budget, "pilot_charge", side_effect=AssertionError),
                  patch.object(budget, "run_until", return_value=0) as launched, patch("builtins.print")):
                budget.run_with_budget(9)
                expected = budget.budget_record(9, 1000, 1500)
                self.assertEqual(budget.effective_budget(first), expected)
                self.assertEqual(launched.call_args.args[1:], ("--compute-to-deadline", expected["compute_end"]))
                self.assertEqual(expected["end"] - original["end"], 4 * 3600)
                self.assertEqual(first.read_bytes(), original_bytes)
                extension = (output / budget.EXTENSION).stat()
                budget.run_with_budget(9)
                self.assertEqual((output / budget.EXTENSION).stat().st_ino, extension.st_ino)
                with self.assertRaisesRegex(ValueError, "Resume"):
                    budget.run_with_budget(5)
                (output / budget.EXTENSION).write_text("{}")
                with self.assertRaisesRegex(ValueError, "extension"):
                    budget.run_with_budget(9)

    def test_new_nine_hour_run_uses_one_budget_record(self):
        import plan_choice_expanded as expanded

        with tempfile.TemporaryDirectory(dir=private_directory(budget.ROOT, ".runtime/tmp")) as tmp:
            root = Path(tmp)
            output = root / "runs" / "expanded"
            with (patch.object(budget, "ROOT", root), patch.object(expanded, "OUTPUT", output),
                  patch.object(budget.time, "time", return_value=2000),
                  patch.object(budget, "pilot_charge", return_value=1200),
                  patch.object(budget, "run_until", return_value=0) as launched, patch("builtins.print")):
                budget.run_with_budget(9)
                expected = budget.budget_record(9, 2000, 1200)
                self.assertEqual(budget.effective_budget(output / "time-budget.json"), expected)
                self.assertEqual(launched.call_args.args[1:], ("--compute-to-deadline", expected["compute_end"]))
                self.assertFalse((output / budget.EXTENSION).exists())


if __name__ == "__main__":
    unittest.main()
