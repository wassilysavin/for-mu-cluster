import ctypes
import errno
import hashlib
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

import qwen_transport
from diagnostics import paired_qwen_runtime as teacher


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.payload = b"official pinned config"
        self.enterContext(patch.object(teacher, "CONFIG_FILES", {"config.json": (len(self.payload), digest(self.payload))}))
        self.enterContext(patch.object(teacher, "configure_private_runtime"))

    def prepare(self):
        def config_download(model_id, revision, name, size, sha, stream):
            self.assertEqual((model_id, revision, name), (teacher.CONFIG_MODEL_ID, teacher.CONFIG_REVISION, "config.json"))
            stream.write(self.payload)
        admit = Mock()
        with patch.object(teacher, "_download", side_effect=config_download):
            result = teacher.prepare_reference(root=self.root, admit_download=admit)
        reserved, = admit.call_args.args
        self.assertGreaterEqual(reserved, len(self.payload))
        self.assertLess(reserved, 1_000_000)
        return result

    def test_only_metadata_goes_to_disk_and_is_reusable_offline(self):
        receipt = self.prepare()
        self.assertEqual(teacher.missing_download_bytes(self.root), 0)
        offline = Mock(side_effect=AssertionError)
        with patch.object(teacher, "_download", offline):
            self.assertEqual(teacher.prepare_reference(root=self.root, download=False, admit_download=offline), receipt)
        directory = teacher.verify_receipt(receipt, self.root)
        self.assertEqual([p.name for p in directory.iterdir()], ["config.json"])
        with self.assertRaises(ValueError):
            teacher.verify_receipt({**receipt, "gguf_bytes": 1}, self.root)
        (directory / "config.json").write_bytes(b"x" * len(self.payload))
        with self.assertRaises(ValueError):
            teacher.missing_download_bytes(self.root)

    def test_disk_guard_and_abort_before_installing_metadata(self):
        with patch.object(teacher, "_download") as download, self.assertRaisesRegex(RuntimeError, "budget"):
            teacher.prepare_reference(root=self.root, admit_download=Mock(side_effect=RuntimeError("budget")))
        download.assert_not_called()
        def reject(*args):
            args[-1].write(b"partial")
            raise OSError("network")
        with patch.object(teacher, "_download", side_effect=reject), self.assertRaises(OSError):
            teacher.prepare_reference(root=self.root, admit_download=Mock())
        self.assertFalse(any((self.root / teacher.CACHE_ROOT).iterdir()))
        with self.assertRaisesRegex(RuntimeError, "offline"):
            teacher.prepare_reference(root=self.root, download=False, admit_download=Mock())

    def test_snapshot_rejects_unpinned_template_overrides(self):
        receipt = self.prepare()
        file = self.root / teacher.CACHE_ROOT / "chat_template.jinja"
        file.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Unpinned"):
            teacher.verify_receipt(receipt, self.root)

    def test_snapshot_symlink_fails_without_reading_referent(self):
        directory = teacher.private_directory(self.root, teacher.CACHE_ROOT)
        (directory / "config.json").symlink_to(self.root / "no-such-file")
        with self.assertRaises(ValueError):
            teacher.missing_download_bytes(self.root)

    @unittest.skipUnless(sys.platform == "linux", "Linux sealed memfd integration")
    def test_one_sealed_gguf_descriptor_can_be_read_by_every_worker(self):
        data = b"GGUF fixture, no executable tensors"
        self.enterContext(patch.object(teacher, "MODEL_FILE_BYTES", len(data)))
        self.enterContext(patch.object(teacher, "WEIGHTS_SHA256", digest(data)))
        receipt = self.prepare()
        with patch.object(teacher, "_download", side_effect=lambda *args: args[-1].write(data)) as get:
            with teacher.open_weights(receipt, root=self.root) as fd:
                self.assertEqual(teacher._weight_path(fd).read_bytes(), data)
                with self.assertRaises(OSError):
                    os.write(fd, b"x")
                script = ("import sys; from diagnostics.paired_qwen_runtime import _descriptor_path; "
                          "sys.stdout.buffer.write(_descriptor_path(int(sys.argv[1])).read_bytes())")
                for _ in range(4):
                    contents = subprocess.check_output([sys.executable, "-B", "-c", script, str(fd)],
                                                       cwd=teacher.ROOT, pass_fds=(fd,))
                    self.assertEqual(contents, data)
            get.assert_called_once()
            with self.assertRaises(OSError):
                os.fstat(fd)
        self.assertFalse(list(self.root.rglob("*.gguf")))

    def test_denied_seals_stop_before_download_and_close_probe(self):
        receipt = self.prepare()
        fd = os.open(self.root / "probe", os.O_CREAT | os.O_RDWR, 0o600)
        refused = PermissionError(errno.EPERM, "seal policy")
        with (patch.object(teacher, "_create_memfd", return_value=fd),
              patch.object(teacher.fcntl, "fcntl", side_effect=refused),
              patch.object(teacher, "_download") as download,
              self.assertRaisesRegex(RuntimeError, "Sealing.*seal policy")):
            with teacher.open_weights(receipt, root=self.root):
                self.fail("Weights became available")
        download.assert_not_called()
        with self.assertRaises(OSError):
            os.fstat(fd)

    def test_model_and_config_pins(self):
        self.assertEqual(teacher.MODEL_FILE_BYTES, 1886997600)
        self.assertEqual(teacher.GGUF_FILE, "Qwen3-4B-Instruct-2507-Q3_K_S.gguf")
        self.assertLess(teacher.CONFIG_FILE_BYTES, 20_000_000)
        self.assertEqual(len(teacher.WEIGHTS_SHA256), 64)


class MemfdTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "platform", "linux"))

    def test_missing_python_binding_uses_libc_and_preserves_kernel_errno(self):
        create = Mock(return_value=117)
        libc = SimpleNamespace(memfd_create=create, syscall=Mock())
        with (patch.object(os, "memfd_create", None, create=True),
              patch.object(ctypes, "CDLL", return_value=libc)):
            self.assertEqual(teacher._create_memfd("probe"), 117)
            create.assert_called_once_with(b"probe", 3)
            self.assertEqual(create.argtypes, (ctypes.c_char_p, ctypes.c_uint))
            create.return_value = -1
            with patch.object(ctypes, "get_errno", return_value=errno.EPERM), self.assertRaises(OSError) as exc:
                teacher._create_memfd("probe")
            self.assertEqual(exc.exception.errno, errno.EPERM)
            libc.syscall.assert_not_called()

    def test_denied_python_call_does_not_retry_other_interfaces(self):
        denied = PermissionError(errno.EPERM, "blocked by kernel")
        with (patch.object(os, "memfd_create", side_effect=denied, create=True),
              patch.object(ctypes, "CDLL") as libc, self.assertRaisesRegex(RuntimeError, "blocked by kernel")):
            teacher._create_memfd("probe")
        libc.assert_not_called()

    def test_syscall_fallback_is_specific_to_linux_x86_64(self):
        syscall = Mock(return_value=117)
        with (patch.object(os, "memfd_create", None, create=True),
              patch.object(ctypes, "CDLL", return_value=SimpleNamespace(syscall=syscall)),
              patch.object(os, "uname", return_value=SimpleNamespace(machine="x86_64"))):
            self.assertEqual(teacher._create_memfd("probe"), 117)
            number, name, flags = syscall.call_args.args
            self.assertEqual((number, name.value, flags.value), (319, b"probe", 3))
            with patch.object(os, "uname", return_value=SimpleNamespace(machine="aarch64")):
                with self.assertRaisesRegex(RuntimeError, "both lack memfd_create"):
                    teacher._create_memfd("probe")
            with patch.object(ctypes, "sizeof", return_value=4), self.assertRaisesRegex(RuntimeError, "both lack"):
                teacher._create_memfd("probe")
            syscall.assert_called_once()

    def test_descriptor_path_uses_readable_alias_with_identical_inode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "fds"
            directory.mkdir()
            with (root / "held").open("w+b") as stream:
                fd = stream.fileno()
                path = directory / str(fd)
                path.write_bytes(b"other inode")
                with patch.object(teacher, "_FD_DIRS", [root / "absent", directory]):
                    with self.assertRaisesRegex(RuntimeError, "different file"):
                        teacher._descriptor_path(fd)
                    path.unlink()
                    path.symlink_to(stream.name)
                    self.assertEqual(teacher._descriptor_path(fd), path)

    @unittest.skipUnless(sys.platform == "linux", "Linux sealed memfd integration")
    def test_linux_seal_and_reopen_without_python_binding(self):
        with patch.object(os, "memfd_create", None, create=True):
            teacher.check_weight_storage()

    @unittest.skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64" and
                         ctypes.sizeof(ctypes.c_void_p) == 8, "Linux x86_64 syscall integration")
    def test_linux_seal_and_reopen_without_python_or_libc_wrapper(self):
        libc = ctypes.CDLL(None, use_errno=True)
        with (patch.object(os, "memfd_create", None, create=True),
              patch.object(ctypes, "CDLL", return_value=SimpleNamespace(syscall=libc.syscall))):
            teacher.check_weight_storage()


class DownloadTests(unittest.TestCase):
    def stream(self, data, size, sha, *, length=None, status=200):
        response = BytesIO(data)
        response.headers = {} if length is None else {"Content-Length": str(length)}
        response.status = status
        output = BytesIO()
        with patch.object(teacher, "build_opener") as build:
            build.return_value.open.return_value = response
            teacher._download("example/repo", "pinned", "fixture", size, sha, output)
            req = build.return_value.open.call_args.args[0]
            self.assertNotIn("Authorization", req.headers)
        return output.getvalue()

    def test_hash_size_and_status(self):
        data = b"file-data"
        sha = digest(data)
        self.assertEqual(self.stream(data, len(data), sha), data)
        for actual, size, mismatched_digest in [(data, 3, sha), (data[:4], len(data), sha),
                                                (data, len(data), "a" * 64)]:
            with self.subTest(actual=actual, size=size), self.assertRaises(ValueError):
                self.stream(actual, size, mismatched_digest)
        with self.assertRaises(ValueError):
            self.stream(data, len(data), sha, length=100)
        with self.assertRaises(ValueError):
            self.stream(data, len(data), sha, status=206)

    def test_official_https_redirects_only(self):
        handler = teacher._HTTPSRedirect()
        req = Request("https://huggingface.co/example")
        official = "https://cas-bridge.xethub.hf.co/weights?sig=example"
        self.assertEqual(handler.redirect_request(req, None, 302, "", {}, official).full_url, official)
        for url in ["http://hf.co/path", "https://hf.co.fake.example/path", "https://user@hf.co/path",
                    "https://hf.co:2000/path"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                handler.redirect_request(req, None, 302, "", {}, url)


class Tokenizer:
    def __init__(self):
        self.input_count = 45

    def __len__(self):
        return 151700

    def __call__(self, rendered, *, add_special_tokens, truncation):
        assert rendered == "rendered" and not (add_special_tokens or truncation)
        return {"input_ids": [2] * self.input_count}

    def decode(self, tokens, **kwargs):
        pieces = {3: '<tool_call>{"name":"repeat_answer","arguments":{"target":"t1.c1"}}</tool_call>',
                  4: "invalid", teacher.VOCAB_SIZE - 1: "", 151645: "<|im_end|>", 151643: "<|endoftext|>"}
        return "".join(pieces[i] for i in tokens)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.prompt = "frozen prompt"
        self.enterContext(patch.object(qwen_transport, "render_prompt", return_value="rendered"))

    def record(self, tokens, finish="eos"):
        eos = tokens[-1] if finish == "eos" else None
        row = {"provider": "qwen3-4b-hermes", "model_id": teacher.MODEL_ID, "revision": teacher.REVISION,
               "reference_fingerprint": teacher.expected_receipt()["fingerprint"],
               "transport_revision": qwen_transport.REVISION,
               "raw_text": self.tokenizer.decode(tokens), "raw_token_ids": tokens,
               "input_tokens": self.tokenizer.input_count, "generated_tokens": len(tokens),
               "max_new_tokens": teacher.RECIPE["max_new_tokens"], "finish_reason": finish,
               "eos_token_id": eos, "eos_token_text": self.tokenizer.decode([eos]) if eos else None,
               "input_sha256": digest(self.prompt.encode()), "rendered_prompt_sha256": digest(b"rendered"),
               "seconds": .1, "peak_allocated_bytes": 100}
        return {**row, **qwen_transport.convert_generation(row)}

    def replay(self, row):
        teacher.verify_generation(row, prompt=self.prompt, tokenizer=self.tokenizer)

    def test_correct_incorrect_and_budget_limited_generations_round_trip(self):
        for row in [self.record([3, 151645]), self.record([4, 151643]), self.record([teacher.VOCAB_SIZE - 1, 151645]),
                    self.record([4] * teacher.RECIPE["max_new_tokens"], finish="length")]:
            self.replay(row)

    def test_refuses_stale_receipt_invalid_tokens_and_tampered_conversions(self):
        row = self.record([3, 151645])
        for key, value in [("finish_reason", "length"), ("rendered_prompt_sha256", "0" * 64),
                           ("reference_fingerprint", "0" * 64), ("raw_text", "altered"),
                           ("native_text", "altered"), ("raw_token_ids", [True, 151645]),
                           ("raw_token_ids", [151645, 4, 151645]), ("raw_token_ids", [3]),
                           ("raw_token_ids", [teacher.VOCAB_SIZE, 151645]), ("generated_tokens", True),
                           ("revision", "legacy"), ("error", "context_overflow"), ("seconds", float("nan"))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.replay({**row, key: value})

    def test_context_limit_is_strict_and_reverified_without_cuda(self):
        self.tokenizer.input_count = teacher.RECIPE["context_tokens"] - teacher.RECIPE["max_new_tokens"]
        self.assertEqual(teacher.preflight_prompt(self.prompt, self.tokenizer), self.tokenizer.input_count)
        self.tokenizer.input_count += 1
        with self.assertRaises(teacher.reference_model.ReferenceContextOverflow) as error:
            teacher.preflight_prompt(self.prompt, self.tokenizer)
        row = teacher.overflow_record(self.prompt, self.tokenizer, error.exception)
        self.assertEqual(row["error"], "context_overflow")
        self.replay(row)
        for key, value in [("input_tokens", 45), ("native_text", "fake call"), ("raw_token_ids", [0]),
                           ("max_new_tokens", 1024), ("rendered_prompt_sha256", "")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.replay({**row, key: value})
        self.tokenizer.input_count = 1
        with self.assertRaises(ValueError):
            teacher.overflow_record(self.prompt, self.tokenizer, error.exception)
        with self.assertRaises(ValueError):
            self.replay(row)
