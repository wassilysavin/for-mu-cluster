from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread, main_thread
from types import SimpleNamespace
import unittest

import distill_resume as recovery


ROOT = Path(__file__).resolve().parents[1]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        private = ROOT / ".runtime/tmp"
        private.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=private)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.frozen = self.output / "frozen.py"
        self.frozen.write_text("# frozen numeric implementation\n")
        self.starts, self.generated = [], []
        self.study = SimpleNamespace(ROOT=ROOT, OUTPUT=self.output, NAME="fixture-study")
        source = recovery.file_record(self.study, self.frozen)
        self.manifest = {"protocol": "fixture-study", "code": {"files": [source]},
                         "teacher": {"fingerprint": "frozen-teacher"}, "source": {"checkpoint": {"sha256": "fixture"}}}
        self.inputs = SimpleNamespace(roots=[{"root_id": f"root-{gpu}-{index}", "gpu": gpu}
                                            for gpu in range(4) for index in range(2)])
        starts, generated = self.starts, self.generated
        class Teacher:
            runtime = None
            def start(self):
                if self.runtime is None:
                    if current_thread() is not main_thread():
                        raise RuntimeError("Wrong creator thread")
                    starts.append(current_thread())
                    self.runtime = object()
                return self.runtime
            def generate(self, prompt):
                self.start()
                generated.append(prompt)
                return "fixture native output"
        self.study.Teacher = Teacher
        self.study.shard = lambda root: root["gpu"]
        self.study.phase_binding = lambda manifest, phase, checkpoint: recovery.digest([manifest, phase, checkpoint])
        self.study.directory = lambda path: (path.mkdir(parents=True, exist_ok=True), path)[1]
        self.study.diagnose = SimpleNamespace(read=lambda path: json.loads(path.read_text()))
        self.study.journal_rows = self.journal
        self.study.freeze = lambda: self.manifest
        self.study.save = self.save
        self.study.collect_phase = self.collect
        self.checkpoint = {"sha256": "fixture"}
        self.binding = self.study.phase_binding(self.manifest, "ordinary", self.checkpoint)
        self.seed(1)

    @staticmethod
    def save(path, value):
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError("Immutable fixture changed")
        else:
            path.write_text(json.dumps(value, sort_keys=True) + "\n")
        return value

    @staticmethod
    def journal(path):
        if not path.exists():
            return []
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            raw = raw[:raw.rfind(b"\n") + 1]
            path.write_bytes(raw)
        return [json.loads(line) for line in raw.splitlines()]

    def seed(self, count):
        folder = self.study.directory(self.output / "ordinary")
        for gpu in range(4):
            rows = [{"root_id": f"root-{gpu}-{index}", "binding": self.binding} for index in range(count)]
            (folder / f"gpu-{gpu}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def collect(self, inputs, manifest, phase, checkpoint, *, generate, limit=None, **options):
        folder = self.study.directory(self.output / phase)
        def worker(gpu):
            planned = [root for root in inputs.roots if root["gpu"] == gpu]
            planned = planned if limit is None else planned[:limit]
            path = folder / f"gpu-{gpu}.jsonl"
            saved = self.journal(path)
            for row in planned[len(saved):]:
                generate(row["root_id"])
                with path.open("a") as stream:
                    stream.write(json.dumps({"root_id": row["root_id"], "binding": self.binding}) + "\n")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))

    def test_warmup_cache_uses_no_model_then_full_phase_launches_from_main_and_preserves_prefixes(self):
        original_freeze = self.study.freeze
        prefixes = {(self.output / "ordinary" / f"gpu-{gpu}.jsonl"): (self.output / "ordinary" / f"gpu-{gpu}.jsonl").read_bytes() for gpu in range(4)}
        teacher = self.study.Teacher()
        with recovery.installed(self.study):
            self.study.freeze()
            self.study.collect_phase(self.inputs, self.manifest, "ordinary", self.checkpoint, generate=teacher.generate, limit=1)
            self.assertEqual(self.starts, [])
            self.study.collect_phase(self.inputs, self.manifest, "ordinary", self.checkpoint, generate=teacher.generate)
            self.assertEqual(self.starts, [main_thread()])
            self.assertEqual(len(self.generated), 4)
            amendment = recovery.file_record(self.study, self.output / "infrastructure" / (recovery.REPAIR + ".json"))
            self.study.freeze()
            value = self.study.save(self.output / "result.json", {"evidence": [amendment]})
            self.assertEqual(value["infrastructure_recovery"], amendment)
            self.study.freeze()
        self.assertIs(self.study.freeze, original_freeze)
        self.assertEqual(self.frozen.read_text(), "# frozen numeric implementation\n")
        for path, prefix in prefixes.items():
            self.assertTrue(path.read_bytes().startswith(prefix))

    def test_fully_cached_phase_never_loads_teacher(self):
        self.seed(2)
        teacher = self.study.Teacher()
        with recovery.installed(self.study):
            self.study.freeze()
            self.study.collect_phase(self.inputs, self.manifest, "ordinary", self.checkpoint, generate=teacher.generate)
        self.assertFalse(self.starts or self.generated)

    def test_source_or_retained_prefix_change_is_rejected(self):
        with recovery.installed(self.study):
            self.study.freeze()
            path = self.output / "ordinary/gpu-0.jsonl"
            path.write_bytes(path.read_bytes().replace(b"root-0-0", b"root-0-X"))
            with self.assertRaisesRegex(ValueError, "prefix changed"):
                self.study.freeze()
        self.assertEqual(self.starts, [])
        self.frozen.write_text("# changed source\n")
        with recovery.installed(self.study):
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                self.study.freeze()

    def test_incomplete_tail_is_recovered_before_prefix_receipt_and_final_binding_is_required(self):
        path = self.output / "ordinary/gpu-0.jsonl"
        prefix = path.read_bytes()
        with path.open("ab") as stream:
            stream.write(b'{"partial":')
        with recovery.installed(self.study):
            self.study.freeze()
            self.assertEqual(path.read_bytes(), prefix)
            with self.assertRaisesRegex(ValueError, "Final evidence"):
                self.study.save(self.output / "result.json", {"evidence": []})
            (self.output / "result.json").write_text(json.dumps({"evidence": [], "infrastructure_recovery": {}}))
            with self.assertRaisesRegex(ValueError, "lost its infrastructure"):
                self.study.freeze()

    def test_wrong_phase_binding_is_rejected_before_backend_start(self):
        with recovery.installed(self.study):
            self.study.freeze()
            with self.assertRaisesRegex(ValueError, "another root or phase"):
                self.study.collect_phase(self.inputs, self.manifest, "ordinary", {"sha256": "other"}, generate=self.study.Teacher().generate)
        self.assertFalse(self.starts or self.generated)


if __name__ == "__main__":
    unittest.main()
