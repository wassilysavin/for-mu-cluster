"""Pinned Qwen3-4B teacher: small metadata on disk and one shared, sealed GGUF in RAM."""

from contextlib import contextmanager
import ctypes
import fcntl
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import stat
import sys
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from private_runtime import ROOT, configure_private_runtime, private_directory
import qwen_transport
import reference_model


MODEL_ID = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"
CONFIG_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
CONFIG_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
GGUF_FILE = "Qwen3-4B-Instruct-2507-Q3_K_S.gguf"
MODEL_FILE_BYTES = 1_886_997_600
WEIGHTS_SHA256 = "0ce20058cc0ed6b6c9213bb383589327e458c12ffce0842fc96867042d669c75"
CACHE_ROOT = ".runtime/paired-qwen3-4b-instruct-2507-config"
LEGACY_CACHE_ROOT = reference_model.CACHE_ROOTS[0]
DISK_RESERVE_BYTES = reference_model.DISK_RESERVE_BYTES
EOS_IDS = frozenset((151643, 151645))
VOCAB_SIZE = 151936
CHUNK = 4 * 1024**2
CONFIG_FILES = {
    "LICENSE": (11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "config.json": (727, "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
    "generation_config.json": (238, "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48"),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9377, "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
CONFIG_FILE_BYTES = sum(size for size, _ in CONFIG_FILES.values())
DEPENDENCIES = {"torch": "2.7.1+cu118", "numpy": "2.2.6", "transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2",
                **reference_model.REFERENCE_DEPENDENCIES}
RECIPE = {**qwen_transport.RECIPE, "weights_storage": "linux-sealed-memfd",
          "transport_revision": qwen_transport.REVISION, "dependencies": DEPENDENCIES.copy(),
          "weight_quantization": "Q3_K_S", "runtime_dtype": "float16", "attention": "sdpa_math",
          "context_tokens": reference_model.CONTEXT_TOKENS, "prefill_chunk": reference_model.PREFILL_CHUNK,
          "model_id": MODEL_ID, "revision": REVISION,
          "config_model_id": CONFIG_MODEL_ID, "config_revision": CONFIG_REVISION}


def expected_receipt():
    result = {"schema": 1, "model_id": MODEL_ID, "revision": REVISION,
              "config_model_id": CONFIG_MODEL_ID, "config_revision": CONFIG_REVISION, "snapshot": CACHE_ROOT,
              "gguf_file": GGUF_FILE, "gguf_bytes": MODEL_FILE_BYTES, "gguf_sha256": WEIGHTS_SHA256,
              "files": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in CONFIG_FILES.items()},
              "recipe": RECIPE.copy()}
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**result, "fingerprint": hashlib.sha256(encoded).hexdigest()}


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if (url.scheme != "https" or url.username is not None or url.password is not None
                or url.port not in (443, None)
                or not any(host == d or host.endswith("." + d) for d in ("huggingface.co", "hf.co"))):
            raise ValueError("Unexpected public Hugging Face download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(model_id, revision, name, size, digest, output):
    url = f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
    opener = build_opener(_HTTPSRedirect())
    request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "gemprf-paired-teacher"})
    seen = 0
    hashed = hashlib.sha256()
    with opener.open(request, timeout=90) as response:
        length = response.headers.get("Content-Length")
        if response.status != 200 or (length is not None and int(length) != size):
            raise ValueError(f"Unexpected download response for {name}")
        while block := response.read(min(CHUNK, size - seen + 1)):
            seen += len(block)
            if seen > size:
                raise ValueError(f"Oversized download for {name}")
            hashed.update(block)
            output.write(block)
    if seen != size or hashed.hexdigest() != digest:
        raise ValueError(f"Downloaded bytes differ from the pin for {name}")


def _verify_metadata(path, size, digest, full_hash):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
            or info.st_mode & 0o022 or info.st_size != size or (full_hash and reference_model.sha256_file(path) != digest)):
        raise ValueError(f"Changed teacher metadata: {path.name}")


def _snapshot(root):
    directory = private_directory(Path(root).resolve(strict=True), CACHE_ROOT)
    for path in directory.iterdir():
        if path.name not in CONFIG_FILES and not (path.name.startswith(".download-") and path.suffix == ".partial"):
            raise ValueError(f"Unpinned file in the teacher snapshot: {path.name}")
    return directory


def missing_download_bytes(root=ROOT):
    directory = _snapshot(root)
    missing = 0
    for name, (size, digest) in CONFIG_FILES.items():
        path = directory / name
        try:
            _verify_metadata(path, size, digest, full_hash=True)
        except FileNotFoundError:
            missing += size
    return missing


def verify_receipt(receipt, root=ROOT, *, full_hash=True):
    if receipt != expected_receipt():
        raise ValueError("Changed paired teacher identity, assets or recipe")
    directory = _snapshot(root)
    for name, (size, digest) in CONFIG_FILES.items():
        _verify_metadata(directory / name, size, digest, full_hash)
    return directory


def prepare_reference(*, root=ROOT, admit_download, download=True):
    root = Path(root).resolve(strict=True)
    configure_private_runtime(root)
    directory = private_directory(root, CACHE_ROOT)
    missing = missing_download_bytes(root)
    if missing and not download:
        raise RuntimeError("Pinned teacher metadata is unavailable offline")
    if missing:
        reserved = missing + (1 + len(CONFIG_FILES)) * max(4096, os.statvfs(root).f_frsize)
        reference_model.require_space(root, reserved)
        admit_download(reserved)
    for name, (size, digest) in CONFIG_FILES.items():
        target = directory / name
        if target.exists():
            continue
        with NamedTemporaryFile(dir=directory, prefix=".download-", suffix=".partial", delete=False) as temporary:
            partial = Path(temporary.name)
            try:
                _download(CONFIG_MODEL_ID, CONFIG_REVISION, name, size, digest, temporary)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary.close()
                os.replace(partial, target)
            finally:
                partial.unlink(missing_ok=True)
    receipt = expected_receipt()
    verify_receipt(receipt, root)
    return receipt


# Linux UAPI values also cover Python builds compiled against older system headers.
_MEMFD_FLAGS = getattr(os, "MFD_CLOEXEC", 1) | getattr(os, "MFD_ALLOW_SEALING", 2)
_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_ALL_SEALS = 0x0F  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
_FD_DIRS = (Path("/proc/self/fd"), Path("/dev/fd"))


def _create_memfd(name):
    if sys.platform != "linux":
        raise RuntimeError(f"The teacher's anonymous memory file requires Linux; detected {sys.platform}")
    native = getattr(os, "memfd_create", None)
    if native is not None:
        try:
            return native(name, _MEMFD_FLAGS)
        except OSError as error:
            raise RuntimeError(f"os.memfd_create failed: {error}") from error

    libc = ctypes.CDLL(None, use_errno=True)
    create = getattr(libc, "memfd_create", None)
    if create is not None:
        create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
        create.restype = ctypes.c_int
        fd = create(name.encode(), _MEMFD_FLAGS)
    elif os.uname().machine == "x86_64" and ctypes.sizeof(ctypes.c_void_p) == 8:
        syscall = libc.syscall
        syscall.argtypes = (ctypes.c_long,)
        syscall.restype = ctypes.c_long
        # __NR_memfd_create in Linux arch/x86/entry/syscalls/syscall_64.tbl.
        fd = syscall(319, ctypes.c_char_p(name.encode()), ctypes.c_uint(_MEMFD_FLAGS))
    else:
        raise RuntimeError(f"Python and libc both lack memfd_create on {os.uname().machine}")
    if fd < 0:
        number = ctypes.get_errno()
        raise OSError(number, f"Linux memfd_create failed: {os.strerror(number)}")
    return fd


def _descriptor_path(fd):
    held = os.fstat(fd)
    failures = []
    for directory in _FD_DIRS:
        path = directory / str(fd)
        try:
            with path.open("rb") as stream:
                if os.path.samestat(held, os.fstat(stream.fileno())) and stream.tell() == 0:
                    return path
            failures.append(f"{path}: different file or unexpected read offset")
        except OSError as error:
            failures.append(str(error))
    raise RuntimeError("Cannot reopen the anonymous weights descriptor: " + "; ".join(failures))


def _seal(fd):
    try:
        fcntl.fcntl(fd, _ADD_SEALS, _ALL_SEALS)
        applied = fcntl.fcntl(fd, _GET_SEALS)
    except OSError as error:
        raise RuntimeError(f"Sealing the teacher's anonymous memory file failed: {error}") from error
    if applied & _ALL_SEALS != _ALL_SEALS:
        raise RuntimeError("Kernel did not apply all four required seals to the teacher's memory file")


def check_weight_storage():
    """Exercise Linux storage and loader-path permissions before downloading model weights."""
    fd = _create_memfd("paired-teacher-probe")
    try:
        os.write(fd, b"GGUF")
        _seal(fd)
        if _descriptor_path(fd).read_bytes() != b"GGUF":
            raise RuntimeError("Could not read back the sealed teacher memory probe")
    finally:
        os.close(fd)


@contextmanager
def open_weights(receipt, *, root=ROOT):
    """Stream the pinned GGUF once and inherit this descriptor in every worker."""
    verify_receipt(receipt, root)
    check_weight_storage()
    fd = _create_memfd(GGUF_FILE)
    try:
        with os.fdopen(os.dup(fd), "wb") as stream:
            _download(MODEL_ID, REVISION, GGUF_FILE, MODEL_FILE_BYTES, WEIGHTS_SHA256, stream)
        _seal(fd)
        yield fd
    finally:
        os.close(fd)


def _weight_path(fd):
    info = os.fstat(fd)
    path = _descriptor_path(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 0 or info.st_size != MODEL_FILE_BYTES
            or fcntl.fcntl(fd, _GET_SEALS) & _ALL_SEALS != _ALL_SEALS
            or reference_model.sha256_file(path) != WEIGHTS_SHA256):
        raise ValueError("Teacher weight descriptor does not match the sealed GGUF")
    return path


def check_dependencies():
    try:
        installed = {name: version(name) for name in DEPENDENCIES}
    except PackageNotFoundError as error:
        raise RuntimeError(f"Missing pinned Qwen dependency: {error.name}") from error
    if installed != DEPENDENCIES:
        raise RuntimeError(f"Reference worker dependency mismatch: {installed}; expected {DEPENDENCIES}")
    return installed


def load_tokenizer(receipt, root=ROOT):
    configure_private_runtime(root)
    snapshot = verify_receipt(receipt, root)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template or set(tokenizer.decode([i], skip_special_tokens=False) for i in EOS_IDS) != {
        "<|im_end|>", "<|endoftext|>"
    }:
        raise ValueError("Pinned Qwen tokenizer has a different template or EOS mapping")
    return tokenizer


def _prompt_info(prompt, tokenizer):
    rendered = qwen_transport.render_prompt(tokenizer, prompt)
    count = len(tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"])
    return count, hashlib.sha256(rendered.encode()).hexdigest()


def preflight_prompt(prompt, tokenizer):
    """Count the complete rendered prompt on CPU with the same completion reserve as generation."""
    count, _ = _prompt_info(prompt, tokenizer)
    budget = RECIPE["max_new_tokens"]
    if count + budget > RECIPE["context_tokens"]:
        raise reference_model.ReferenceContextOverflow(count, budget, RECIPE["context_tokens"])
    return count


def _identity(prompt, count, rendered_digest):
    return {"provider": "qwen3-4b-hermes", "model_id": MODEL_ID, "revision": REVISION,
            "reference_fingerprint": expected_receipt()["fingerprint"],
            "transport_revision": qwen_transport.REVISION, "input_tokens": count,
            "input_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "rendered_prompt_sha256": rendered_digest,
            "max_new_tokens": RECIPE["max_new_tokens"]}


def _overflow(identity):
    return {**identity, "error": "context_overflow", "finish_reason": "context_overflow",
            "context_tokens": RECIPE["context_tokens"], "raw_text": "", "raw_token_ids": [],
            "generated_tokens": 0, "native_text": "", "complete": False, "transport_valid": False,
            "transport_error": "context_overflow", "call_count": 0,
            "eos_token_id": None, "eos_token_text": None, "seconds": 0.0, "peak_allocated_bytes": 0}


def overflow_record(prompt, tokenizer, error):
    count, digest = _prompt_info(prompt, tokenizer)
    budget, context = RECIPE["max_new_tokens"], RECIPE["context_tokens"]
    if (not isinstance(error, reference_model.ReferenceContextOverflow) or count + budget <= context or
            (error.input_tokens, error.max_new_tokens, error.context_tokens) != (count, budget, context)):
        raise ValueError("Unverified teacher context overflow")
    return _overflow(_identity(prompt, count, digest))


def _verify_fields(record, expected):
    for key, value in expected.items():
        if key not in record or type(record[key]) is not type(value) or record[key] != value:
            raise ValueError(f"Saved teacher generation differs at {key}")


def verify_generation(record, *, prompt, tokenizer):
    """Replay tokenization and lexical transport from saved IDs, including genuine model failures."""
    if not isinstance(record, dict):
        raise ValueError("Expected a saved Qwen generation object")
    input_tokens, rendered_digest = _prompt_info(prompt, tokenizer)
    expected = _identity(prompt, input_tokens, rendered_digest)
    if input_tokens + expected["max_new_tokens"] > RECIPE["context_tokens"]:
        _verify_fields(record, _overflow(expected))
        return
    if record.get("error") is not None:
        raise ValueError("Unexpected provider error on a supported context length")
    tokens = record.get("raw_token_ids")
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= expected["max_new_tokens"]
            or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in tokens)
            or any(token in EOS_IDS for token in tokens[:-1])):
        raise ValueError("Invalid saved teacher token IDs")
    if tokens[-1] in EOS_IDS:
        expected.update(finish_reason="eos", eos_token_id=tokens[-1],
                        eos_token_text=tokenizer.decode([tokens[-1]], skip_special_tokens=False))
    elif len(tokens) == expected["max_new_tokens"]:
        expected.update(finish_reason="length", eos_token_id=None, eos_token_text=None)
    else:
        raise ValueError("Saved generation ended without EOS before the output limit")
    expected.update(raw_text=tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    generated_tokens=len(tokens))
    expected.update(qwen_transport.convert_generation({**expected, "raw_token_ids": tokens}))
    _verify_fields(record, expected)
    seconds = record.get("seconds")
    peak = record.get("peak_allocated_bytes")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
            or type(peak) is not int or peak < 0):
        raise ValueError("Invalid saved teacher resource metrics")


class Runtime(qwen_transport.Runtime):
    def __init__(self, receipt, device, *, weights_fd, root=ROOT):
        configure_private_runtime(root)
        snapshot = verify_receipt(receipt, root)
        weights = _weight_path(weights_fd)
        check_dependencies()
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_CACHE_DISABLE="1")
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The paired teacher requires its allocated CUDA GPU")
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, _ = torch.cuda.mem_get_info(self.device)
        if free < 18 * 1024**3:
            raise RuntimeError("The 4B worker needs 18 GiB of free GPU memory for FP16 inference")
        self.tokenizer = load_tokenizer(receipt, root)
        self.model = reference_model.load_gguf_model(snapshot, weights, torch.float16)
        self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        for name, parameter in self.model.named_parameters():
            if not torch.isfinite(parameter).all():
                raise FloatingPointError(f"Nonfinite FP16 teacher parameter: {name}")
        self.receipt = receipt
        gc.collect()

    def generate_record(self, prompt, max_tokens=RECIPE["max_new_tokens"]):
        if max_tokens != RECIPE["max_new_tokens"]:
            raise ValueError("Changed paired teacher completion budget")
        row = super().generate_record(prompt, max_tokens)
        return {**row, "provider": "qwen3-4b-hermes", "model_id": MODEL_ID, "revision": REVISION,
                "reference_fingerprint": self.receipt["fingerprint"]}
