from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from training.scenario_rollout import collect_shard


class Budget:
    def writing(self, size):
        return nullcontext()


def walk(root, registry):
    first, second = (turn["case_id"] for turn in root["turns"])
    shown = yield first, first
    yield second, second + ":" + shown["raw_text"] + ":" + shown["finish_reason"]


def decode(ids, skip_special_tokens=False):
    return str(ids[0])


def generate(prompt):
    return {"input_sha256": sha256(prompt.encode()).hexdigest(), "raw_ids": [37, 50], "raw_text": "37"}


class ScenarioRolloutTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "gpu-0.jsonl"
        self.roots = [{"turns": [{"case_id": f"{i}-{j}"} for j in (1, 2)]} for i in range(5)]

    def collect(self, fn=generate, binding="original"):
        return collect_shard(self.path, self.roots, binding, None, walk, decode, fn, lambda: None, Budget())

    def test_restart_replays_committed_inputs_and_continues_missing_group(self):
        def interrupted(prompt):
            if prompt.startswith("4-"):
                raise RuntimeError("interrupted")
            return generate(prompt)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.collect(interrupted)
        prompts = []

        def track(prompt):
            prompts.append(prompt)
            return generate(prompt)

        output = self.collect(track)
        self.assertEqual(["4-1", "4-2:37:complete_batch"], prompts)
        self.assertEqual(10, len(output))
        self.assertEqual(self.collect(lambda _: self.fail("completed run regenerated")), output)
        with self.assertRaisesRegex(ValueError, "checksum or binding"):
            self.collect(binding="another-checkpoint")

    def test_detects_corruption_and_changed_dialogue_on_replay(self):
        self.collect()
        rows = self.path.read_text().splitlines()
        wrong = json.loads(rows[0])
        wrong["rows"][1]["raw_ids"] = [25, 50]
        self.path.write_text(json.dumps(wrong) + "\n" + rows[1] + "\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.collect()
        self.path.write_text("\n".join(rows) + "\n")
        self.roots.reverse()
        with self.assertRaisesRegex(ValueError, "prompt changed"):
            self.collect()

    def test_incomplete_outputs_enter_the_followup_as_incomplete(self):
        def truncated(prompt):
            value = generate(prompt)
            value["raw_ids"] = [37] * 512
            return value

        output = self.collect(truncated)
        self.assertFalse(output["0-1"]["complete"])
        self.assertEqual(sha256(b"0-2:37:length").hexdigest(), output["0-2"]["prompt_sha256"])

    def test_provider_failure_writes_no_training_observations(self):
        with self.assertRaisesRegex(ValueError, "generation failed"):
            self.collect(lambda _: {"error": "context_overflow"})
        self.assertFalse(self.path.exists())
