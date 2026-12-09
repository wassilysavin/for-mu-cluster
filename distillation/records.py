"""Bounded JSON journal records with lossless teacher-token reconstruction."""

import base64
from functools import lru_cache
import hashlib
import json
import re
import struct
from threading import Lock
import zlib


CODEC = "gemprf-u32le-zlib-v1"
MAX_RECORD_BYTES = 2 * 1024**2
TEACHER_PROVIDER = "qwen3.8-27b-llamacpp"
MAX_TOKENS, VOCAB_SIZE = 4096, 248320
_TOKENIZER_LOCK = Lock()


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":")).encode()
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("Invalid JSON journal record") from error


def _identity(row):
    _require(type(row) is dict, "Journal record must be a JSON object")
    names = [name for name in ("root_id", "case_id") if name in row]
    _require(len(names) == 1 and type(row[names[0]]) is str and bool(row[names[0]]),
             "Journal record requires exactly one root_id or case_id")
    return names[0], row[names[0]]


def _limit(max_bytes):
    _require(type(max_bytes) is int and 0 < max_bytes <= MAX_RECORD_BYTES,
             "Invalid journal record limit")
    return 4 * max_bytes + 65536


def _teacher_nodes(value, path=(), depth=0):
    _require(depth <= 64, "Journal record nesting exceeds its limit")
    if type(value) is dict:
        _require(all(type(key) is str for key in value), "Journal object keys must be strings")
        if value.get("provider") == TEACHER_PROVIDER:
            yield path, value
            return
        for key, child in value.items():
            yield from _teacher_nodes(child, (*path, key), depth + 1)
    elif type(value) is list:
        for index, child in enumerate(value):
            yield from _teacher_nodes(child, (*path, index), depth + 1)
    else:
        _require(value is None or type(value) in (str, bool, int, float), "Journal values must be JSON values")


def _tokens(values):
    _require(type(values) is list and len(values) <= MAX_TOKENS
             and all(type(value) is int and 0 <= value < VOCAB_SIZE for value in values),
             "Invalid teacher raw_token_ids")
    return values


@lru_cache(maxsize=1)
def _tokenizer():
    import teacher38
    return teacher38.load_tokenizer(teacher38.expected_identity())


def _decode(values):
    with _TOKENIZER_LOCK:
        return _tokenizer().decode(values, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicated journal JSON property")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("Nonfinite journal JSON value")


def envelope(row, max_bytes=MAX_RECORD_BYTES):
    """Keep the original canonical hash while storing teacher tokens only once."""
    packed_limit = _limit(max_bytes)
    name, identifier = _identity(row)
    originals = list(_teacher_nodes(row))
    raw = _canonical(row)
    _require(len(raw) <= max_bytes, "One journal record exceeds its restored byte limit")
    packed = json.loads(raw)
    nodes = list(_teacher_nodes(packed))
    _require(len(nodes) == len(originals), "Journal teacher records changed during canonicalization")
    paths = []
    for path, generation in nodes:
        values = _tokens(generation.get("raw_token_ids"))
        _require("raw_ids" not in generation and type(generation.get("raw_text")) is str,
                 "Teacher journal requires one token array and its raw text")
        _require(_decode(values) == generation["raw_text"], "Teacher raw text differs from its pinned token decoding")
        generation["raw_token_ids"] = base64.b64encode(struct.pack(f"<{len(values)}I", *values)).decode()
        del generation["raw_text"]
        paths.append(list(path))
    body = _canonical({"schema": 1, "row": packed, "teacher_paths": paths})
    _require(len(body) <= packed_limit, "One packed journal record exceeds its byte limit")
    return {"codec": CODEC, "sha256": hashlib.sha256(raw).hexdigest(), name: identifier,
            "payload": base64.b64encode(zlib.compress(body, 9)).decode()}


def unpack(value, max_bytes=MAX_RECORD_BYTES):
    """Restore exact raw generations on CPU and verify the original canonical hash."""
    packed_limit = _limit(max_bytes)
    _require(type(value) is dict and value.get("codec") == CODEC, "Unknown journal codec")
    names = [name for name in ("root_id", "case_id") if name in value]
    _require(len(names) == 1 and set(value) == {"codec", "sha256", "payload", names[0]},
             "Invalid journal envelope fields")
    name = names[0]
    _require(type(value[name]) is str and bool(value[name]) and type(value["sha256"]) is str
             and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]), "Invalid journal envelope identity")
    payload = value["payload"]
    _require(type(payload) is str and len(payload) <= 4 * ((packed_limit + 65538) // 3 + 1),
             "Oversized or invalid journal payload")
    try:
        compressed = base64.b64decode(payload, validate=True)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(compressed, packed_limit + 1)
        _require(len(raw) <= packed_limit and decoder.eof and not decoder.unused_data
                 and not decoder.unconsumed_tail, "Invalid or oversized compressed journal record")
        body = json.loads(raw, object_pairs_hook=_object, parse_constant=_nonfinite)
    except (TypeError, ValueError, UnicodeError, zlib.error, RecursionError) as error:
        raise ValueError("Invalid compressed journal payload") from error
    _require(type(body) is dict and set(body) == {"schema", "row", "teacher_paths"}
             and type(body["schema"]) is int and body["schema"] == 1, "Invalid journal packed structure")
    row, paths = body["row"], body["teacher_paths"]
    _require(_identity(row) == (name, value[name]), "Journal record identity differs from its envelope")
    nodes = dict(_teacher_nodes(row))
    _require(type(paths) is list and all(type(path) is list and len(path) <= 64
             and all(type(part) in (str, int) for part in path) for path in paths),
             "Invalid teacher token paths")
    keys = [tuple(path) for path in paths]
    _require(len(set(keys)) == len(keys) and set(keys) == set(nodes),
             "Packed teacher paths or providers changed")
    restored_teacher_bytes = 0
    for path in keys:
        generation = nodes[path]
        encoded = generation.get("raw_token_ids")
        _require("raw_text" not in generation and "raw_ids" not in generation and type(encoded) is str
                 and len(encoded) <= 4 * ((4 * MAX_TOKENS + 2) // 3), "Invalid packed teacher token fields")
        try:
            token_bytes = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError("Invalid packed teacher token bytes") from error
        _require(len(token_bytes) % 4 == 0 and len(token_bytes) <= 4 * MAX_TOKENS,
                 "Invalid packed teacher token width")
        values = _tokens([item[0] for item in struct.iter_unpack("<I", token_bytes)])
        text = _decode(values)
        _require(type(text) is str, "Pinned teacher tokenizer returned invalid text")
        restored_teacher_bytes += len(_canonical(values)) + len(_canonical(text))
        _require(restored_teacher_bytes <= max_bytes, "Restored teacher evidence exceeds its byte limit")
        generation["raw_token_ids"], generation["raw_text"] = values, text
    restored = _canonical(row)
    _require(len(restored) <= max_bytes, "Restored journal record exceeds its byte limit")
    _require(hashlib.sha256(restored).hexdigest() == value["sha256"], "Restored journal record checksum differs")
    return row
