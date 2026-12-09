import json
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Semaphore
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import qwen_transport
import teacher38 as teacher


CALLS = [{"name": "get_default_value", "arguments": {"subject": "default_hrf.t"}},
         {"name": "repeat_answer", "arguments": {"target": "t4.c1"}}]
FINAL = "\n".join("<tool_call>" + json.dumps(call) + "</tool_call>" for call in CALLS)


class Tokenizer:
    def __init__(self, length=3):
        self.length = length
        self.text = {11: "Check the history carefully.", 12: "</think>\n", 13: FINAL,
                     14: "<think>", 15: "not a tool call", 16: " token",
                     17: '<tool_call>{"name":"x","arguments":{"a":1,"a":2}}</tool_call>',
                     18: '<tool_call>{"name":"not_a_known_tool","arguments":{"flag":true}}</tool_call>',
                     248046: "<|im_end|>", 248044: "<|endoftext|>"}

    def __call__(self, *args, **kwargs):
        return {"input_ids": [100] * self.length}

    def decode(self, ids, **kwargs):
        return "".join(self.text[i] for i in ids)


def generation(tokenizer=None, ids=None):
    tokenizer = tokenizer or Tokenizer()
    ids = ids if ids is not None else [11, 12, 13, teacher.EOS_IDS[0]]
    _, _, identity = teacher._input({"fingerprint": "identity"}, tokenizer, "source prompt")
    eos = ids[-1] if ids[-1] in teacher.EOS_IDS else None
    result = {**identity, "raw_text": tokenizer.decode(ids), "raw_token_ids": ids,
              "generated_tokens": len(ids), "seconds": 1.0, "timings": {},
              "finish_reason": "eos" if eos else "length", "eos_token_id": eos,
              "eos_token_text": tokenizer.decode([eos]) if eos else None}
    return {**result, **teacher.convert_generation(result)}


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        base = teacher.ROOT / ".runtime" / "tmp"
        base.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config, self.binary = b"pinned tokenizer", b"pinned ELF fixture"
        self.pin = {"schema": 1, "source_commit": teacher.SOURCE_COMMIT, "cuda": "11.8", "cuda_arch": 70,
                    "url": "https://github.com/wassilysavin/for-mu-cluster/releases/download/distill-backend-v1/llama-server",
                    "bytes": len(self.binary), "sha256": teacher.digest(self.binary)}
        (self.root / "assets").mkdir()
        (self.root / teacher.BACKEND_PIN).write_text(json.dumps(self.pin))
        self.enterContext(patch.object(teacher, "FILES", {"tokenizer.json": (len(self.config), teacher.digest(self.config))}))
        self.enterContext(patch.object(teacher, "configure_private_runtime"))

    def prepare(self):
        admit = Mock()
        def metadata(model, revision, name, size, sha, stream):
            self.assertEqual((model, revision, name), (teacher.CONFIG_MODEL, teacher.CONFIG_REVISION, "tokenizer.json"))
            stream.write(self.config)
        with patch.object(teacher.memory, "_download", side_effect=metadata), \
                patch.object(teacher, "_binary_download", side_effect=lambda pin, stream: stream.write(self.binary)):
            identity = teacher.prepare(root=self.root, admit_download=admit)
        self.assertEqual(admit.call_args.args, (len(self.config) + len(self.binary) + 65536,))
        return identity

    def test_only_small_metadata_and_backend_are_saved_and_json_identity_round_trips(self):
        identity = self.prepare()
        self.assertEqual(json.loads(json.dumps(identity)), identity)
        directory = teacher.verify_identity(identity, self.root)
        self.assertEqual({p.name for p in directory.iterdir()}, {"tokenizer.json", "llama-server"})
        self.assertTrue(os.access(directory / "llama-server", os.X_OK))
        with patch.object(teacher.memory, "_download", side_effect=AssertionError), \
                patch.object(teacher, "_binary_download", side_effect=AssertionError):
            self.assertEqual(teacher.prepare(root=self.root, admit_download=Mock(), download=False), identity)
        self.assertFalse(list(self.root.rglob("*.gguf")))

    def test_aggregate_disk_admission_precedes_every_download(self):
        with patch.object(teacher.memory, "_download") as metadata, patch.object(teacher, "_binary_download") as backend, \
                self.assertRaisesRegex(RuntimeError, "budget"):
            teacher.prepare(root=self.root, admit_download=Mock(side_effect=RuntimeError("budget")))
        metadata.assert_not_called()
        backend.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "offline"):
            teacher.prepare(root=self.root, admit_download=Mock(), download=False)

    def test_failed_download_removes_only_its_private_partial(self):
        def fail(*args):
            args[-1].write(b"partial")
            raise OSError("network interrupted")
        with patch.object(teacher.memory, "_download", side_effect=fail), self.assertRaises(OSError):
            teacher.prepare(root=self.root, admit_download=Mock())
        self.assertFalse(list((self.root / teacher.CACHE_ROOT).iterdir()))

    def test_killed_small_download_can_resume_without_touching_other_files(self):
        directory = teacher._cache(self.root)
        script = ("import os,sys; from tempfile import NamedTemporaryFile; "
                  "s=NamedTemporaryFile(dir=sys.argv[1],prefix='.download-',suffix='.partial',delete=False); "
                  "s.write(b'interrupted tokenizer'); s.flush(); os._exit(7)")
        process = subprocess.run([sys.executable, "-B", "-c", script, str(directory)], check=False)
        self.assertEqual(process.returncode, 7)
        partial, = directory.iterdir()
        self.assertEqual(partial.read_bytes(), b"interrupted tokenizer")
        outside = self.root / "unrelated.txt"
        outside.write_bytes(b"keep")
        identity = self.prepare()
        self.assertFalse(partial.exists())
        self.assertEqual(outside.read_bytes(), b"keep")
        teacher.verify_identity(identity, self.root)

    def test_completed_artifacts_remain_reusable_after_stale_partial_cleanup(self):
        identity = self.prepare()
        directory = teacher.verify_identity(identity, self.root)
        partial = directory / ".download-abcd123_.partial"
        partial.write_bytes(b"partial backend")
        partial.chmod(0o600)
        with patch.object(teacher.memory, "_download", side_effect=AssertionError), \
                patch.object(teacher, "_binary_download", side_effect=AssertionError):
            self.assertEqual(teacher.prepare(root=self.root, admit_download=Mock(), download=False), identity)
        self.assertFalse(partial.exists())

    def test_unexpected_files_and_unsafe_partial_files_are_rejected_without_deletion(self):
        directory = teacher._cache(self.root)
        outside = self.root / "unrelated.txt"
        outside.write_bytes(b"keep")
        for kind in ("symlink", "hardlink", "group_writable", "world_writable", "directory", "unexpected"):
            partial = directory / ("notes.txt" if kind == "unexpected" else ".download-abcd123_.partial")
            if kind == "symlink":
                partial.symlink_to(outside)
            elif kind == "hardlink":
                os.link(outside, partial)
            elif kind == "directory":
                partial.mkdir()
            else:
                partial.write_bytes(b"keep")
                partial.chmod(0o660 if kind == "group_writable" else 0o602 if kind == "world_writable" else 0o600)
            with self.subTest(kind=kind), patch.object(teacher.memory, "_download") as download, \
                    self.assertRaises(ValueError):
                teacher.prepare(root=self.root, admit_download=Mock())
            download.assert_not_called()
            self.assertTrue(partial.lstat())
            self.assertEqual(outside.read_bytes(), b"keep")
            if kind == "directory":
                partial.rmdir()
            else:
                partial.unlink()

    def test_foreign_partial_and_mixed_unexpected_inventory_are_not_deleted(self):
        directory = teacher._cache(self.root)
        partial = directory / ".download-abcd123_.partial"
        partial.write_bytes(b"partial")
        partial.chmod(0o600)
        with patch.object(teacher.os, "getuid", return_value=os.getuid() + 1), self.assertRaises(ValueError):
            teacher._clear_stale_downloads(directory, {"tokenizer.json", "llama-server"})
        self.assertEqual(partial.read_bytes(), b"partial")
        unexpected = directory / "notes.txt"
        unexpected.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            teacher.prepare(root=self.root, admit_download=Mock())
        self.assertEqual(partial.read_bytes(), b"partial")
        self.assertEqual(unexpected.read_bytes(), b"keep")

    def test_tampering_override_and_symlink_are_rejected(self):
        identity = self.prepare()
        directory = teacher.verify_identity(identity, self.root)
        extra = directory / "special_tokens_map.json"
        extra.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unpinned"):
            teacher.verify_identity(identity, self.root)
        extra.unlink()
        file = directory / "tokenizer.json"
        file.write_bytes(b"x" * len(self.config))
        with self.assertRaisesRegex(ValueError, "Changed"):
            teacher.verify_identity(identity, self.root)
        file.unlink()
        file.symlink_to(self.root / "missing")
        with self.assertRaises(ValueError):
            teacher.prepare(root=self.root, admit_download=Mock())

    def test_backend_pin_admits_only_frozen_cuda_and_source(self):
        for field, value in (("source_commit", "0" * 40), ("cuda", "12.8"), ("cuda_arch", 80),
                             ("sha256", "x" * 64), ("url", "https://example.com/llama-server")):
            with self.subTest(field=field):
                (self.root / teacher.BACKEND_PIN).write_text(json.dumps({**self.pin, field: value}))
                with self.assertRaisesRegex(ValueError, "Unpinned"):
                    teacher.expected_identity(self.root)

    def test_host_ram_guard_precedes_large_weight_download(self):
        identity = self.prepare()
        with patch.object(teacher.memory, "check_weight_storage"), \
                patch.object(teacher, "_available_memory", return_value=teacher.MODEL_BYTES), \
                patch.object(teacher.memory, "_download") as download, self.assertRaisesRegex(RuntimeError, "host RAM"):
            with teacher.weights(identity, root=self.root):
                self.fail("RAM admission bypassed")
        download.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Sealed memfd requires Linux")
    def test_weights_stay_in_sealed_ram_and_are_closed(self):
        identity = self.prepare()
        data = b"GGUF fixture, no executable tensors"
        with patch.object(teacher, "MODEL_BYTES", len(data)), patch.object(teacher, "MODEL_SHA256", teacher.digest(data)), \
                patch.object(teacher.memory, "_download", side_effect=lambda *args: args[-1].write(data)) as download:
            with teacher.weights(identity, root=self.root) as fd:
                self.assertEqual(teacher._weight_path(fd).read_bytes(), data)
                with self.assertRaises(OSError):
                    os.write(fd, b"x")
            with self.assertRaises(OSError):
                os.fstat(fd)
        download.assert_called_once()
        self.assertFalse(list(self.root.rglob("*.gguf")))


class PromptTests(unittest.TestCase):
    def test_official_template_uses_supported_strong_reasoning_and_preserves_task(self):
        from tests.test_qwen_transport import prompt
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "rendered"
        self.assertEqual(teacher.render_prompt(tokenizer, prompt()), "rendered")
        tokenizer.apply_chat_template.assert_called_once_with(qwen_transport.adapt_prompt(prompt()),
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
            preserve_thinking=False, reasoning_effort="xhigh")


class BackendProcessTests(unittest.TestCase):
    def test_available_ram_uses_linux_memavailable_without_new_packages(self):
        with patch.object(Path, "read_text", return_value="MemTotal: 50000 kB\nMemAvailable: 45000 kB\n"):
            self.assertEqual(teacher._available_memory(), 45000 * 1024)
        for value in ("", "MemAvailable: -3 kB\n", "MemAvailable: 30 B\n", "MemAvailable: 30 kB\nMemAvailable: 40 kB\n"):
            with patch.object(Path, "read_text", return_value=value), self.assertRaises(RuntimeError):
                teacher._available_memory()

    def test_server_preserves_raw_control_tokens_and_inherits_shared_lease(self):
        process = Mock(stdout=StringIO(""))
        process.poll.return_value = None
        process.wait.return_value = 0
        with patch.object(teacher, "configure_private_runtime"), \
                patch.object(teacher, "verify_identity", return_value=teacher.ROOT), \
                patch.object(teacher, "_weight_path", return_value=Path("/proc/self/fd/101")), \
                patch.object(teacher, "load_tokenizer", return_value=Tokenizer()), \
                patch.object(teacher, "_library_paths", return_value=["/private-fixture/cuda/lib"]), \
                patch.object(teacher, "_free_port", return_value=12345), \
                patch.object(teacher.subprocess, "Popen", return_value=process) as launch, \
                patch.object(teacher.Runtime, "_request", side_effect=[{}, {"tokens": [100] * 3}]) as request:
            with teacher.Runtime({"fingerprint": "identity"}, 101, lease_fd=202):
                argv = launch.call_args.args[0]
                self.assertIn("--special", argv)
                self.assertEqual(argv[argv.index("--ctx-size") + 1], str(4 * 65536))
                self.assertEqual(argv[argv.index("--parallel") + 1], "4")
                self.assertEqual(launch.call_args.kwargs["pass_fds"], (101, 202))
                self.assertIn("127.0.0.1", argv)
                self.assertTrue(request.call_args.args[1]["parse_special"])
        process.terminate.assert_called_once()

    def test_parent_death_signal_is_armed_before_exec_and_races_are_rejected(self):
        libc = SimpleNamespace(prctl=Mock(return_value=0))
        with patch.object(teacher.sys, "platform", "linux"), patch.object(teacher.ctypes, "CDLL", return_value=libc), \
                patch.object(teacher.os, "getppid", return_value=42), patch.object(teacher.os, "execv") as execute:
            teacher._server_child(42, ["/pinned/llama-server", "--version"])
            libc.prctl.assert_called_once_with(1, teacher.signal.SIGKILL, 0, 0, 0)
            execute.assert_called_once_with("/pinned/llama-server", ["/pinned/llama-server", "--version"])
            execute.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "coordinator exited"):
                teacher._server_child(43, ["/pinned/llama-server"])
            execute.assert_not_called()


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(teacher, "render_prompt", return_value="rendered prompt"))
        self.tokenizer = Tokenizer()
        self.identity = {"fingerprint": "identity"}

    def verify(self, record, prompt="source prompt"):
        teacher.verify_record(record, prompt=prompt, identity=self.identity, tokenizer=self.tokenizer)

    def test_reasoning_is_retained_and_only_complete_final_calls_become_targets(self):
        record = generation()
        self.verify(record)
        self.assertTrue(record["complete"])
        self.assertIn("Check the history", record["raw_text"])
        self.assertNotIn("raw_ids", record)
        self.assertEqual(record["native_text"], qwen_transport.encode_native(CALLS))
        self.assertNotIn("Check the history", record["native_text"])
        self.assertEqual(record["call_count"], 2)

    def test_conversion_is_lexical_and_preserves_unknown_tools_for_the_executor(self):
        record = generation(ids=[12, 18, teacher.EOS_IDS[1]])
        self.verify(record)
        self.assertTrue(record["transport_valid"])
        self.assertIn("not_a_known_tool", record["native_text"])
        self.assertIn("flag:true", record["native_text"])

    def test_malformed_final_duplicate_keys_and_missing_thinking_boundary_fail(self):
        for ids in ([11, 13, teacher.EOS_IDS[0]], [14, 12, 13, teacher.EOS_IDS[0]],
                    [12, 15, teacher.EOS_IDS[0]], [12, 17, teacher.EOS_IDS[0]],
                    [12, 12, 13, teacher.EOS_IDS[0]]):
            with self.subTest(ids=ids):
                record = generation(ids=ids)
                self.verify(record)
                self.assertFalse(record["complete"])
                self.assertEqual(record["transport_error"], "invalid_qwen_output")
                self.assertEqual(record["native_text"], "")

    def test_length_limit_never_admits_a_complete_prefix(self):
        record = generation(ids=[12, 13] + [16] * (teacher.MAX_NEW - 2))
        self.verify(record)
        self.assertEqual(record["finish_reason"], "length")
        self.assertEqual(record["transport_error"], "incomplete_qwen_output")
        self.assertFalse(record["complete"])

    def test_prompt_raw_tokens_and_decoded_conversion_are_bound(self):
        record = generation()
        for field, value in (("input_sha256", "0" * 64), ("raw_text", "changed"),
                             ("native_text", "changed"), ("eos_token_id", teacher.EOS_IDS[1]),
                             ("generated_tokens", 50), ("transport_valid", False), ("seconds", float("nan")),
                             ("raw_ids", [1, 2])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify({**record, field: value})
        with self.assertRaises(ValueError):
            self.verify(record, prompt="different source")

    def test_invalid_token_types_early_eos_and_unexplained_partial_fail(self):
        for ids in ([True, teacher.EOS_IDS[0]], [-1, teacher.EOS_IDS[0]],
                    [teacher.VOCAB_SIZE, teacher.EOS_IDS[0]], [teacher.EOS_IDS[0], 13], [11, 12, 13]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.verify({**generation(), "raw_token_ids": ids})

    def runtime(self, *, length=3):
        runtime = teacher.Runtime.__new__(teacher.Runtime)
        runtime.identity, runtime.tokenizer = self.identity, Tokenizer(length)
        runtime._tokenizer_lock, runtime._slots = Lock(), Semaphore(teacher.PARALLEL)
        record = generation(runtime.tokenizer)
        answer = {"tokens": record["raw_token_ids"], "content": record["raw_text"].removesuffix("<|im_end|>"),
                  "stop_type": "eos", "truncated": False, "tokens_evaluated": length, "timings": {}}
        runtime._request = Mock(return_value=answer)
        return runtime, answer

    def test_runtime_supplies_explicit_greedy_tokens_and_verifies_backend_receipts(self):
        runtime, _ = self.runtime()
        result = runtime.generate_record("source prompt")
        self.verify(result)
        endpoint, request = runtime._request.call_args.args
        self.assertEqual(endpoint, "/completion")
        self.assertEqual(request["prompt"], [100] * 3)
        self.assertEqual((request["temperature"], request["n_predict"], request["samplers"]), (0, 4096, ["temperature"]))
        self.assertFalse(request["cache_prompt"])
        self.assertTrue(request["return_tokens"])
        for field, value in (("truncated", True), ("stop_type", "word"), ("tokens_evaluated", 2),
                             ("content", "modified"), ("tokens", [])):
            runtime, answer = self.runtime()
            answer[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                runtime.generate_record("source prompt")

    def test_overflow_is_recorded_without_any_inference_and_cannot_be_forged(self):
        runtime, _ = self.runtime(length=teacher.CONTEXT - teacher.MAX_NEW + 1)
        result = runtime.generate_record("source prompt")
        runtime._request.assert_not_called()
        self.assertEqual(result["error"], "context_overflow")
        teacher.verify_record(result, prompt="source prompt", identity=self.identity, tokenizer=runtime.tokenizer)
        with self.assertRaises(ValueError):
            self.verify(result)


if __name__ == "__main__":
    unittest.main()
