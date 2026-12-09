"""Pinned Qwen3.8 teacher with four-GPU inference and RAM-only model weights."""

from collections import deque
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile
from threading import Lock, Semaphore, Thread
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener

from diagnostics import paired_qwen_runtime as memory
from private_runtime import ROOT, configure_private_runtime, private_directory
import qwen_transport
import reference_model


MODEL_ID = "unsloth/Qwen3.8-27B-GGUF"
MODEL_REVISION = "4a03c640833598c0fb5ddd11e846135e906eb764"
MODEL_FILE = "Qwen3.8-27B-Q8_0.gguf"
MODEL_BYTES = 29_047_086_048
MODEL_SHA256 = "a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348"
CONFIG_MODEL = "Qwen/Qwen3.8-27B"
CONFIG_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SOURCE_COMMIT = "ee3a81919c06e80d264a0d5ce3b5df6e5f49d722"
CACHE_ROOT = ".runtime/distillation-qwen38"
BACKEND_PIN = "assets/teacher38-backend.json"
CONTEXT = 65536
MAX_NEW = 4096
PARALLEL = 4
EOS_IDS = (248046, 248044)
VOCAB_SIZE = 248320
FILES = {
    "LICENSE": (11544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a"),
    "tokenizer.json": (12809320, "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
    "tokenizer_config.json": (9984, "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e"),
    "chat_template.jinja": (9004, "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375"),
    "generation_config.json": (202, "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"),
}
RECIPE = {
    "schema": 1, "model": MODEL_ID, "revision": MODEL_REVISION, "weight_file": MODEL_FILE,
    "weight_bytes": MODEL_BYTES, "weight_sha256": MODEL_SHA256, "weight_format": "Q8_0",
    "config_model": CONFIG_MODEL, "config_revision": CONFIG_REVISION,
    "backend_source": SOURCE_COMMIT, "cuda": "11.8", "cuda_arch": 70,
    "devices": [0, 1, 2, 3], "split": "layer", "context_per_slot": CONTEXT, "slots": PARALLEL,
    "max_new_tokens": MAX_NEW, "thinking": True, "reasoning_effort": "xhigh",
    "decoding": "greedy", "seed": 1729, "flash_attention": False, "cache_type": "f32",
    "transport": {**qwen_transport.RECIPE, "thinking": True, "max_new_tokens": MAX_NEW},
    "weights_storage": "linux-sealed-memfd",
}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


def expected_identity(root=ROOT):
    root = Path(root).resolve(strict=True)
    pin = root / BACKEND_PIN
    if pin.is_symlink() or not pin.is_file():
        raise ValueError("Missing authenticated Qwen3.8 backend pin")
    backend = json.loads(pin.read_bytes())
    if (backend.get("schema") != 1 or backend.get("source_commit") != SOURCE_COMMIT
            or backend.get("cuda") != "11.8" or backend.get("cuda_arch") != 70
            or not isinstance(backend.get("url"), str)
            or not backend["url"].startswith("https://github.com/wassilysavin/for-mu-cluster/releases/download/")
            or type(backend.get("bytes")) is not int or not 0 < backend["bytes"] < 300_000_000
            or not isinstance(backend.get("sha256"), str) or len(backend["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in backend["sha256"])):
        raise ValueError("Unpinned Qwen3.8 backend")
    value = {"recipe": RECIPE, "backend": backend,
             "files": {name: {"bytes": size, "sha256": sha} for name, (size, sha) in FILES.items()}}
    return {**value, "fingerprint": digest(value)}


def _verified_file(path, size, sha):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
            or info.st_mode & 0o022 or info.st_size != size or reference_model.sha256_file(path) != sha):
        raise ValueError(f"Changed teacher artifact: {path.name}")


def _cache(root):
    return private_directory(Path(root).resolve(strict=True), CACHE_ROOT)


def _clear_stale_downloads(directory, expected):
    stale = []
    for path in directory.iterdir():
        if path.name in expected:
            continue
        if not re.fullmatch(r"\.download-[a-z0-9_]{8}\.partial", path.name):
            raise ValueError("Unpinned file in the teacher artifact directory")
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o022):
            raise ValueError("Unsafe interrupted teacher download; no files were removed")
        stale.append(path)
    for path in stale:
        path.unlink()


def verify_identity(identity, root=ROOT):
    if identity != expected_identity(root):
        raise ValueError("Teacher implementation or backend identity changed")
    directory = _cache(root)
    if {path.name for path in directory.iterdir()} != set(FILES) | {"llama-server"}:
        raise ValueError("Unpinned file in the teacher artifact directory")
    for name, (size, sha) in FILES.items():
        _verified_file(directory / name, size, sha)
    backend = identity["backend"]
    _verified_file(directory / "llama-server", backend["bytes"], backend["sha256"])
    return directory


def _binary_download(pin, stream):
    request = Request(pin["url"], headers={"Accept-Encoding": "identity", "User-Agent": "gemprf-distillation"})
    count, checksum = 0, hashlib.sha256()
    with build_opener().open(request, timeout=90) as response:
        if response.status != 200:
            raise ValueError("Unexpected backend download response")
        while data := response.read(min(memory.CHUNK, pin["bytes"] - count + 1)):
            count += len(data)
            if count > pin["bytes"]:
                raise ValueError("Oversized teacher backend")
            checksum.update(data)
            stream.write(data)
    if count != pin["bytes"] or checksum.hexdigest() != pin["sha256"]:
        raise ValueError("Teacher backend bytes differ from the pin")


def prepare(*, admit_download, root=ROOT, download=True):
    """Provision small public artifacts only; model tensors are streamed separately."""
    root = Path(root).resolve(strict=True)
    configure_private_runtime(root)
    identity = expected_identity(root)
    directory = _cache(root)
    desired = {**FILES, "llama-server": (identity["backend"]["bytes"], identity["backend"]["sha256"])}
    _clear_stale_downloads(directory, desired)
    missing = []
    for name, (size, sha) in desired.items():
        try:
            _verified_file(directory / name, size, sha)
        except FileNotFoundError:
            missing.append(name)
    if missing and not download:
        raise RuntimeError("The pinned Qwen3.8 backend or tokenizer is unavailable offline")
    if missing:
        reserved = sum(desired[name][0] for name in missing) + 65536
        reference_model.require_space(directory, reserved)
        admit_download(reserved)
    for name in missing:
        with NamedTemporaryFile(dir=directory, prefix=".download-", suffix=".partial", delete=False) as stream:
            staged = Path(stream.name)
            try:
                if name == "llama-server":
                    _binary_download(identity["backend"], stream)
                else:
                    size, sha = FILES[name]
                    memory._download(CONFIG_MODEL, CONFIG_REVISION, name, size, sha, stream)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                staged.chmod(0o700 if name == "llama-server" else 0o600)
                os.replace(staged, directory / name)
            finally:
                staged.unlink(missing_ok=True)
    verify_identity(identity, root)
    return identity


def load_tokenizer(identity, root=ROOT):
    verify_identity(identity, root)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(_cache(root), local_files_only=True, trust_remote_code=False)
    if tuple(tokenizer.decode([i], skip_special_tokens=False) for i in EOS_IDS) != ("<|im_end|>", "<|endoftext|>"):
        raise ValueError("Teacher tokenizer has an unexpected EOS mapping")
    return tokenizer


def render_prompt(tokenizer, prompt):
    return tokenizer.apply_chat_template(qwen_transport.adapt_prompt(prompt), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True,
                                         preserve_thinking=False, reasoning_effort="xhigh")


def _available_memory():
    rows = [line.split() for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")]
    if (len(rows) != 1 or len(rows[0]) != 3 or rows[0][2] != "kB" or not rows[0][1].isdigit()):
        raise RuntimeError("The teacher could not establish available host RAM")
    return int(rows[0][1]) * 1024


@contextmanager
def weights(identity, *, root=ROOT):
    verify_identity(identity, root)
    memory.check_weight_storage()
    if _available_memory() < MODEL_BYTES + 2 * 1024**3:
        raise RuntimeError("The teacher needs 29.05 GB of available host RAM plus a 2 GiB reserve")
    fd = memory._create_memfd(MODEL_FILE)
    try:
        with os.fdopen(os.dup(fd), "wb") as stream:
            memory._download(MODEL_ID, MODEL_REVISION, MODEL_FILE, MODEL_BYTES, MODEL_SHA256, stream)
        memory._seal(fd)
        yield fd
    finally:
        os.close(fd)


def _weight_path(fd):
    path = memory._descriptor_path(fd)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 0 or info.st_size != MODEL_BYTES
            or memory.fcntl.fcntl(fd, memory._GET_SEALS) & memory._ALL_SEALS != memory._ALL_SEALS
            or reference_model.sha256_file(path) != MODEL_SHA256):
        raise ValueError("Teacher weights differ from their sealed GGUF receipt")
    return path


def convert_generation(record):
    result = {"complete": False, "native_text": "", "transport_valid": False, "transport_error": None, "call_count": 0}
    if record.get("error") == "context_overflow":
        return {**result, "transport_error": "context_overflow"}
    if record.get("finish_reason") != "eos":
        return {**result, "transport_error": "incomplete_qwen_output"}
    try:
        marker, text = record["eos_token_text"], record["raw_text"]
        if record["raw_token_ids"][-1] != record["eos_token_id"] or marker not in ("<|im_end|>", "<|endoftext|>"):
            raise ValueError("Missing EOS")
        if not text.endswith(marker):
            raise ValueError("EOS text differs")
        body = text[:-len(marker)]
        if body.count("</think>") != 1 or "<think>" in body:
            raise ValueError("Thinking boundary differs from the official template")
        final = body.split("</think>", 1)[1]
        calls = qwen_transport.parse_calls(final)
        return {**result, "complete": True, "native_text": qwen_transport.encode_native(calls),
                "transport_valid": True, "call_count": len(calls)}
    except (ValueError, KeyError, TypeError, IndexError, UnicodeError, RecursionError):
        return {**result, "transport_error": "invalid_qwen_output"}


def _input(identity, tokenizer, prompt):
    rendered = render_prompt(tokenizer, prompt)
    tokens = tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"]
    return rendered, tokens, {
        "provider": "qwen3.8-27b-llamacpp", "reference_fingerprint": identity["fingerprint"],
        "input_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "input_tokens": len(tokens), "max_new_tokens": MAX_NEW, "context_tokens": CONTEXT,
    }


def verify_record(record, *, prompt, identity, tokenizer):
    """Reproduce prompt identity, output decoding and lexical conversion without inference."""
    if "raw_ids" in record:
        raise ValueError("Teacher evidence requires one authoritative raw_token_ids array")
    _, tokens, expected = _input(identity, tokenizer, prompt)
    if len(tokens) + MAX_NEW > CONTEXT:
        expected.update(error="context_overflow", finish_reason="context_overflow", raw_text="",
                        raw_token_ids=[], generated_tokens=0, eos_token_id=None, eos_token_text=None,
                        seconds=0.0, timings={})
    else:
        ids = record.get("raw_token_ids")
        if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_NEW
                or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in ids)
                or any(i in EOS_IDS for i in ids[:-1])):
            raise ValueError("Invalid teacher generation tokens")
        if ids[-1] in EOS_IDS:
            stop, eos = "eos", ids[-1]
        elif len(ids) == MAX_NEW:
            stop, eos = "length", None
        else:
            raise ValueError("Incomplete teacher output without a terminal reason")
        expected.update(finish_reason=stop, raw_token_ids=ids, generated_tokens=len(ids),
                        raw_text=tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                        eos_token_id=eos, eos_token_text=tokenizer.decode([eos], skip_special_tokens=False) if eos else None)
        if record.get("error") is not None:
            raise ValueError("Unexpected teacher provider error")
    expected.update(convert_generation(expected))
    if any(record.get(key) != value or type(record.get(key)) is not type(value) for key, value in expected.items()):
        raise ValueError("Saved teacher generation no longer reproduces")
    seconds = record.get("seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid teacher duration")


def _library_paths():
    site = Path(sysconfig.get_paths()["purelib"])
    roots = [site / "nvidia" / name / "lib" for name in ("cuda_runtime", "cublas")]
    if not all(path.is_dir() for path in roots):
        raise RuntimeError("The teacher needs the existing CUDA 11 runtime and cuBLAS libraries in the project environment")
    return [str(path) for path in roots]


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Runtime:
    def __init__(self, identity, weights_fd, devices=(0, 1, 2, 3), *, root=ROOT, lease_fd=None):
        self.root, self.identity = Path(root).resolve(strict=True), identity
        configure_private_runtime(self.root)
        directory = verify_identity(identity, self.root)
        if tuple(devices) != (0, 1, 2, 3):
            raise ValueError("The frozen teacher recipe uses all four visible GPUs")
        path = _weight_path(weights_fd)
        self.tokenizer = load_tokenizer(identity, self.root)
        self._tokenizer_lock, self._slots = Lock(), Semaphore(PARALLEL)
        self._tail = deque(maxlen=200)
        self._http = build_opener(ProxyHandler({}))
        self._key = os.urandom(24).hex()
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        argv = [str(directory / "llama-server"), "--model", str(path),
                "--host", "127.0.0.1", "--port", str(port), "--api-key", self._key,
                "--no-webui", "--no-context-shift", "--special", "--ctx-size", str(CONTEXT * PARALLEL),
                "--parallel", str(PARALLEL), "--batch-size", "512", "--ubatch-size", "128",
                "--n-gpu-layers", "999", "--device", "CUDA0,CUDA1,CUDA2,CUDA3",
                "--split-mode", "layer", "--tensor-split", "1,1,1,1",
                "--cache-type-k", "f32", "--cache-type-v", "f32", "--flash-attn", "off"]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*_library_paths(), env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
        inherited = (weights_fd,) if lease_fd is None else (weights_fd, lease_fd)
        self.process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--server-child",
                                        str(os.getpid()), *argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1, env=env, pass_fds=inherited)
        self._drainer = Thread(target=self._drain, daemon=True)
        self._drainer.start()
        try:
            deadline = monotonic() + 1200
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError("Teacher backend failed during loading: " + self._log_tail())
                try:
                    self._request("/health", None, timeout=2)
                    break
                except (OSError, ValueError):
                    if monotonic() >= deadline:
                        raise RuntimeError("Teacher backend loading timed out: " + self._log_tail())
                    sleep(1)
            probe = "<|im_start|>system\nGEM-pRF tokenization λ <tool_call>\n<|im_end|>\n"
            expected = self.tokenizer(probe, add_special_tokens=False, truncation=False)["input_ids"]
            if self._request("/tokenize", {"content": probe, "add_special": False, "parse_special": True})["tokens"] != expected:
                raise ValueError("GGUF tokenizer and official tokenizer disagree")
        except BaseException:
            self.close()
            raise

    def _log_tail(self):
        return "\n".join(self._tail)[-3000:]

    def _drain(self):
        for line in self.process.stdout:
            self._tail.append(line.rstrip()[:1000])

    def _request(self, endpoint, data, timeout=1800):
        body = None if data is None else json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        request = Request(self.url + endpoint, data=body,
                          headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
        with self._http.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError("Teacher backend returned an unexpected HTTP status")
            payload = response.read(4 * 1024**2 + 1)
            if len(payload) > 4 * 1024**2:
                raise ValueError("Teacher backend response exceeded the record limit")
            return json.loads(payload)

    def generate_record(self, prompt):
        with self._slots:
            with self._tokenizer_lock:
                _, tokens, identity = _input(self.identity, self.tokenizer, prompt)
            if len(tokens) + MAX_NEW > CONTEXT:
                record = {**identity, "error": "context_overflow", "finish_reason": "context_overflow",
                          "raw_text": "", "raw_token_ids": [], "generated_tokens": 0,
                          "eos_token_id": None, "eos_token_text": None, "seconds": 0.0, "timings": {}}
                return {**record, **convert_generation(record)}
            started = monotonic()
            answer = self._request("/completion", {"prompt": tokens, "n_predict": MAX_NEW, "temperature": 0,
                "seed": 1729, "stream": False, "return_tokens": True, "cache_prompt": False,
                "stop": [], "samplers": ["temperature"], "repeat_penalty": 1.0, "n_keep": 0})
            if answer.get("truncated") is not False or answer.get("stop_type") not in ("eos", "limit"):
                raise ValueError("Teacher backend truncated the context or returned an unsupported stop")
            ids = answer.get("tokens")
            if not isinstance(ids, list) or not ids:
                raise ValueError("Teacher backend omitted raw generated tokens")
            with self._tokenizer_lock:
                text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                eos = ids[-1] if answer["stop_type"] == "eos" else None
                marker = self.tokenizer.decode([eos], skip_special_tokens=False) if eos is not None else None
            if (answer.get("content") not in (text, text[:-len(marker)] if marker else text)
                    or (eos is not None and eos not in EOS_IDS)
                    or answer.get("tokens_evaluated") != len(tokens)):
                raise ValueError("Teacher backend output or evaluated prompt differs from its token receipt")
            record = {**identity, "raw_text": text, "raw_token_ids": ids,
                      "generated_tokens": len(ids), "finish_reason": "eos" if eos else "length",
                      "eos_token_id": eos, "eos_token_text": marker, "seconds": monotonic() - started,
                      "timings": answer.get("timings", {})}
            result = {**record, **convert_generation(record)}
            with self._tokenizer_lock:
                verify_record(result, prompt=prompt, identity=self.identity, tokenizer=self.tokenizer)
            return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if hasattr(self, "_drainer"):
            self._drainer.join(timeout=2)
        if self.process.stdout:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _server_child(parent, argv):
    if sys.platform != "linux" or not argv:
        raise RuntimeError("The teacher backend requires Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not bind teacher lifetime to its coordinator")
    if os.getppid() != parent:
        raise RuntimeError("Teacher coordinator exited before backend startup")
    os.execv(argv[0], argv)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--server-child":
        _server_child(int(sys.argv[2]), sys.argv[3:])
    else:
        raise SystemExit("Use the distillation comparison runner to hold the shared execution lease.")
