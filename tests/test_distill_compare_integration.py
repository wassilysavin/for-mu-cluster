from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import distill_compare as compare
from distillation import data, scoring
from eval_tools.diagnose_data import compactObservation
from eval_tools.diagnose_dev import full_observation
from eval_tools.io import digest
from evaluation import api
from evaluation.history_train import renderPrompt
from private_runtime import private_directory
from training import scenario_dev
import week_train


class DistillationFlowTests(unittest.TestCase):
    def test_matched_rounds_resume_from_each_arm_and_completed_report_needs_no_models(self):
        temporary = TemporaryDirectory(dir=private_directory(compare.ROOT, ".runtime/tmp"))
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        output = directory / "experiment"
        source_file = directory / "starting-checkpoint.safetensors"
        source_file.write_bytes(b"CPU fixture; not model weights")
        source = {"checkpoint": compare.file(source_file), "source": "saved new checkpoint"}
        full = data.load_inputs()
        root = full.roots[0]
        first_root = next(row["dialogue_id"] for row in full.panel.plan if row["dialogue_id"])
        panel = SimpleNamespace(registry=full.registry, bundleHash=full.panel.bundleHash,
                                plan=[row for row in full.panel.plan if row["dialogue_id"] == first_root]
                                + [next(row for row in full.panel.plan if row["cohort"] == "outside_scope")])
        inputs = SimpleNamespace(roots=[root], registry=full.registry, panel=panel,
                                 replay_ids={"one-common-replay"}, receipts=full.receipts)
        tokenizer = week_train.load_tokenizer()
        tokenizer_path = compare.ROOT / "assets/tokenizer.json"
        assets = {"tokenizer": (tokenizer_path, compare.file(tokenizer_path))}
        core, harness = api(), scenario_dev.make_harness(api())
        attempts, targets, refreshed = {}, {}, {}
        trained, teacher_calls, student_checkpoints, dev_calls = {}, [], [], []
        failed_once = False

        def generation(calls, prompt):
            raw = core.encodeCalls(calls)
            ids = tokenizer.encode(raw, add_special_tokens=False).ids
            self.assertEqual(ids[-1], 50)
            return {"raw_text": raw, "raw_ids": ids, "complete": True,
                    "finish_reason": "complete_batch", "input_sha256": digest(prompt), "transport_valid": True}

        def transcript(tag=None):
            frames = data.trajectory(root, inputs.registry)
            frame = next(frames)
            records = {}
            for index in range(3):
                targets[frame.prompt] = generation(frame.resolved["allowed_batches"][0], frame.prompt)
                wrong = ([{"name": "get_units", "arguments": {"subject": "TR"}}],
                         [{"name": "get_default_value", "arguments": {"subject": "width"}}],
                         [{"name": "explain_purpose", "arguments": {"subject": "hemi"}}])
                calls = wrong[int(tag)] if tag is not None and index == 0 else frame.resolved["allowed_batches"][0]
                records[frame.prompt] = generation(calls, frame.prompt)
                if index < 2:
                    frame = frames.send(records[frame.prompt])
            return records

        transcript()
        starting = source["checkpoint"]
        checkpoints = {arm: [starting] for arm in compare.ARMS}
        for number in range(compare.ROUNDS):
            for arm in compare.ARMS:
                checkpoint = output / "jobs" / f"{arm}-{number + 1}.safetensors"
                checkpoints[arm].append({"path": str(checkpoint.relative_to(compare.ROOT))})
            key = checkpoints["correction"][number]["path"]
            attempts[key] = transcript(str(number))

        class Budget:
            def __init__(self, *args, **kwargs):
                pass

            @contextmanager
            def writing(self, *args):
                yield {}

        class Teacher:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *error):
                return False

            def generate(self, prompt):
                teacher_calls.append(prompt)
                payload = week_train.visible(prompt[prompt.index(week_train.USER_TURN):])
                self_test.assertNotIn("allowed_batches", payload)
                self_test.assertNotIn("expected_model_call_batches", payload)
                return targets[prompt]

            def verify(self, record, prompt):
                self_test.assertEqual(record, targets[prompt])

        self_test = self

        def student(checkpoint, manifest_assets, gpu):
            key = str(checkpoint.relative_to(compare.ROOT))
            student_checkpoints.append(key)
            return SimpleNamespace(close=lambda: None), lambda prompt: attempts[key][prompt]

        def prepare(folder, examples, supplied_assets, **options):
            rows = list(examples)
            arm = options["binding"]["arm"]
            number = options["binding"]["round"]
            refreshed[(arm, number)] = rows
            self.assertEqual(options["group_draws"], {"scenario": 3, "scientific_replay": 1})
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1]["group"], "scientific_replay")
            self.assertEqual(rows[-1]["model_input"], replay_prefix + replay["input_suffix"])
            return SimpleNamespace(exposure={"presentations": 4, "updates": 1}, rows=rows)

        def train(folder, *, arm, round_index, initial_checkpoint, **options):
            nonlocal failed_once
            expected = checkpoints[arm][round_index]["path"]
            self.assertEqual(initial_checkpoint[1]["path"], expected)
            if round_index == 1 and arm == "ordinary" and not failed_once:
                failed_once = True
                raise OSError("Simulated interruption before second-round training")
            path = compare.ROOT / checkpoints[arm][round_index + 1]["path"]
            compare.directory(path.parent)
            payload = json.dumps({"arm": arm, "round": round_index, "initial": initial_checkpoint[1]}, sort_keys=True).encode()
            if path.exists():
                self.assertEqual(path.read_bytes(), payload)
            else:
                path.write_bytes(payload)
                trained[(arm, round_index)] = compare.file(path)
            return {"checkpoint": compare.file(path), "exposure": options["prepared"].exposure}

        def evaluate(supplied_inputs, manifest, name, checkpoint, *, cached_only=False):
            dev_calls.append((name, cached_only))
            path = compare.directory(output / "eval" / name) / "observations.json"
            if cached_only:
                self.assertTrue(path.exists())
                rows = json.loads(path.read_text())
            else:
                rows, states = [], {}
                for row in panel.plan:
                    before = states.get(row["dialogue_id"]) or harness.initial(inputs.registry, row)
                    resolved = harness.resolve(row, before)
                    prompt = renderPrompt(inputs.registry, core, before, resolved["question"])
                    full_row = full_observation(panel, harness, row, before, resolved, prompt,
                                               generation(resolved["allowed_batches"][0], prompt))
                    rows.append(compactObservation(full_row))
                    if row["dialogue_id"]:
                        states[row["dialogue_id"]] = full_row["after"]
                compare.save(path, rows)
            return rows, {"checkpoint": checkpoint, "scores": scoring.summarize(panel, rows),
                          "shards": [compare.file(path)]}

        @contextmanager
        def lease(*args):
            yield 41

        replay, replay_prefix = next(data.replay_examples(full))
        hardware = {"fixture": "four GPUs mocked; no CUDA operations"}
        with patch.object(compare, "OUTPUT", output), patch.object(compare.data, "load_inputs", return_value=inputs), \
                patch.object(compare, "load_source", return_value=(None, source)), \
                patch.object(compare.scenario, "inputs", return_value=(assets, None)), \
                patch.object(compare.scenario, "implementation", return_value={"files": []}), \
                patch.object(compare.ledger, "code_record", return_value={"files": [{"path": "fixture", "sha256": "0" * 64}]}), \
                patch.object(compare.ledger, "execution_lease", side_effect=lease), \
                patch.object(compare.teacher38, "expected_identity", return_value={"teacher": "CPU fixture"}), \
                patch.object(compare.diagnose, "DiskBudget", Budget), \
                patch.object(compare.run, "four_gpu_identity", return_value=hardware) as gpu_identity, \
                patch.object(compare, "Teacher", Teacher), patch.object(compare, "release_cuda"), \
                patch.object(compare.diagnose, "student_provider", side_effect=student), \
                patch.object(compare.data, "replay_examples", side_effect=lambda _: iter([(replay, replay_prefix)])), \
                patch.object(compare.distill_training, "prepare_examples", side_effect=prepare), \
                patch.object(compare.distill_training, "train_round", side_effect=train), \
                patch.object(compare, "evaluate", side_effect=evaluate), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(OSError, "Simulated interruption"):
                compare.execute()
            self.assertTrue((output / "round-1/result.json").exists())
            self.assertFalse((output / "result.json").exists())
            compare.execute()
            result = json.loads((output / "result.json").read_text())
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(result["rounds"]), compare.ROUNDS)
            self.assertEqual(len(trained), 2 * compare.ROUNDS)
            self.assertEqual(len(teacher_calls), 3 * (compare.ROUNDS + 1))
            self.assertEqual(student_checkpoints, [checkpoints["correction"][index]["path"] for index in range(compare.ROUNDS)])
            for number in range(compare.ROUNDS):
                left, right = refreshed[("ordinary", number)], refreshed[("correction", number)]
                self.assertEqual([row["case_id"] for row in left], [row["case_id"] for row in right])
                self.assertNotEqual(left[1]["model_input"], right[1]["model_input"])
            self.assertEqual(len({refreshed[("correction", number)][1]["model_input"] for number in range(compare.ROUNDS)}), compare.ROUNDS)
            previous_teacher_calls, previous_student_loads = len(teacher_calls), len(student_checkpoints)
            with patch.object(compare, "Teacher", side_effect=AssertionError("Completed report loaded the teacher")), \
                    patch.object(compare.teacher38, "weights", side_effect=AssertionError("Completed report downloaded weights")), \
                    patch.object(compare.diagnose, "student_provider", side_effect=AssertionError("Completed report loaded student")):
                compare.execute(report_only=True)
            self.assertEqual((len(teacher_calls), len(student_checkpoints)), (previous_teacher_calls, previous_student_loads))
            self.assertEqual(sum(cached for _, cached in dev_calls), 1 + 2 * compare.ROUNDS)
            self.assertEqual(gpu_identity.call_count, 3)
            source_file.write_bytes(b"Changed source checkpoint")
            with self.assertRaises(ValueError):
                compare.execute(report_only=True)
        self.assertIsNone(compare.diagnose.ACTIVE_BUDGET)


if __name__ == "__main__":
    unittest.main()
