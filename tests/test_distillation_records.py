import base64
from copy import deepcopy
import json
import struct
import unittest
from unittest.mock import Mock, patch
import zlib

from distillation import records


class Tokenizer:
    text = {1: "Consider the original history.\n", 2: "</think>\n", 3: "<tool_call>",
            4: '{"name":"repeat_answer","arguments":{"target":"t4.c1"}}',
            5: "</tool_call>", 6: "different", 248046: "<|im_end|>"}

    def decode(self, values, **kwargs):
        return "".join(self.text[value] for value in values)


def teacher_generation():
    ids = [1, 2, 3, 4, 5, 248046]
    return {"provider": records.TEACHER_PROVIDER, "raw_token_ids": ids,
            "raw_text": Tokenizer().decode(ids), "native_text": "preserved native batch",
            "finish_reason": "eos", "complete": True, "input_sha256": "a" * 64,
            "reference_fingerprint": "pinned", "seconds": 1.25, "transport_valid": True,
            "timings": {"prompt_ms": 4.5}, "extra": {"typed": [None, False, 0, "λ"]}}


def body(value):
    return json.loads(zlib.decompress(base64.b64decode(value["payload"])))


def changed(value, mutate):
    result, packed = deepcopy(value), body(value)
    mutate(packed)
    result["payload"] = base64.b64encode(zlib.compress(records._canonical(packed), 9)).decode()
    return result


class JournalRecordTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = self.enterContext(patch.object(records, "_tokenizer", return_value=Tokenizer()))

    def test_generic_root_and_dev_observation_round_trip_without_tokenizer(self):
        for row in ({"root_id": "scenario-1", "turns": [{"generation": {"raw_ids": [1, 50],
                       "raw_text": "native", "complete": True}, "score": {"success": False}}]},
                    {"case_id": "dev-1-t2", "generation": {"provider": "student", "raw_ids": [50]},
                     "array": [1, False, "λ", None], "score": 0.125}):
            with self.subTest(row=row):
                envelope = records.envelope(row)
                self.assertEqual(records.unpack(envelope), row)
                self.assertEqual(set(envelope), {"codec", "sha256", "payload", "root_id" if "root_id" in row else "case_id"})
                self.assertEqual(body(envelope)["teacher_paths"], [])
        self.tokenizer.assert_not_called()

    def test_teacher_storage_uses_u32le_once_and_restores_every_original_field(self):
        row = {"root_id": "root-1", "turns": [{"case_id": "t1", "generation": teacher_generation()},
                                                   {"case_id": "t2", "generation": teacher_generation()}]}
        original = deepcopy(row)
        value = records.envelope(row)
        packed = body(value)
        self.assertEqual(row, original)
        self.assertEqual(packed["teacher_paths"], [["turns", 0, "generation"], ["turns", 1, "generation"]])
        for turn in packed["row"]["turns"]:
            generation = turn["generation"]
            self.assertNotIn("raw_text", generation)
            self.assertIsInstance(generation["raw_token_ids"], str)
            blob = base64.b64decode(generation["raw_token_ids"], validate=True)
            self.assertEqual(list(struct.unpack("<6I", blob)), teacher_generation()["raw_token_ids"])
            self.assertEqual(generation["native_text"], "preserved native batch")
        restored = records.unpack(value)
        self.assertEqual(restored, original)
        self.assertIn("Consider the original history", restored["turns"][0]["generation"]["raw_text"])
        self.assertEqual(records._canonical(restored), records._canonical(original))

    def test_teacher_empty_context_overflow_tokens_are_preserved(self):
        generation = {**teacher_generation(), "raw_token_ids": [], "raw_text": "", "complete": False,
                      "error": "context_overflow", "finish_reason": "context_overflow"}
        row = {"case_id": "overflow", "generation": generation}
        self.assertEqual(records.unpack(records.envelope(row)), row)

    def test_wrong_original_raw_text_is_never_omitted(self):
        row = {"case_id": "bad", "generation": {**teacher_generation(), "raw_text": "altered reasoning"}}
        with self.assertRaisesRegex(ValueError, "raw text differs"):
            records.envelope(row)

    def test_teacher_integer_overflow_types_and_second_token_array_fail(self):
        for values in ([True], [-1], [2**32], [records.VOCAB_SIZE], [1.25], "1", [1] * (records.MAX_TOKENS + 1)):
            with self.subTest(values=str(values)[:40]), self.assertRaises(ValueError):
                records.envelope({"case_id": "bad", "generation": {**teacher_generation(), "raw_token_ids": values}})
        with self.assertRaises(ValueError):
            records.envelope({"case_id": "bad", "generation": {**teacher_generation(), "raw_ids": [1]}})

    def test_token_bytes_width_out_of_vocab_and_malformed_base64_fail(self):
        value = records.envelope({"case_id": "teacher", "generation": teacher_generation()})
        for blob in ("!!", base64.b64encode(b"123").decode(),
                     base64.b64encode(struct.pack("<I", 2**32 - 1)).decode(),
                     base64.b64encode(b"\0" * (4 * records.MAX_TOKENS + 4)).decode()):
            mutated = changed(value, lambda row: row["row"]["generation"].__setitem__("raw_token_ids", blob))
            with self.subTest(blob=blob[:20]), self.assertRaises(ValueError):
                records.unpack(mutated)

    def test_changed_teacher_tokens_or_metadata_fail_original_checksum(self):
        value = records.envelope({"root_id": "teacher", "generation": teacher_generation()})
        for mutate in (lambda row: row["row"]["generation"].__setitem__("raw_token_ids", base64.b64encode(struct.pack("<I", 6)).decode()),
                       lambda row: row["row"]["generation"].__setitem__("native_text", "changed")):
            with self.subTest(mutate=mutate), self.assertRaisesRegex(ValueError, "checksum"):
                records.unpack(changed(value, mutate))

    def test_provider_and_path_tampering_fail_before_tokenizer_access(self):
        value = records.envelope({"case_id": "teacher", "generation": teacher_generation()})
        self.tokenizer.reset_mock()
        for mutate in (lambda row: row["row"]["generation"].__setitem__("provider", "other"),
                       lambda row: row.__setitem__("teacher_paths", []),
                       lambda row: row["teacher_paths"].append(["generation"]),
                       lambda row: row.__setitem__("teacher_paths", [[True]])):
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                records.unpack(changed(value, mutate))
        self.tokenizer.assert_not_called()

    def test_unknown_codec_bad_hash_identity_and_trailing_compression_fail(self):
        value = records.envelope({"case_id": "case", "value": "unchanged"})
        for field, altered in (("codec", "unknown"), ("sha256", "0" * 64), ("case_id", "other"),
                               ("payload", "!not base64")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                records.unpack({**value, field: altered})
        for suffix in (b"trailing", zlib.compress(b"second stream")):
            altered = {**value, "payload": base64.b64encode(base64.b64decode(value["payload"]) + suffix).decode()}
            with self.assertRaises(ValueError):
                records.unpack(altered)
        with self.assertRaises(ValueError):
            records.unpack({**value, "extra": True})

    def test_compression_bomb_and_restored_size_limits_are_bounded(self):
        value = records.envelope({"case_id": "case", "value": "safe"})
        bomb = zlib.compress(b" " * (records._limit(128) + 1), 9)
        with self.assertRaisesRegex(ValueError, "compressed"):
            records.unpack({**value, "payload": base64.b64encode(bomb).decode()}, max_bytes=128)
        with self.assertRaisesRegex(ValueError, "byte limit"):
            records.envelope({"case_id": "case", "value": "x" * 1000}, max_bytes=128)
        full = records.envelope({"case_id": "case", "value": "x" * 1000})
        with self.assertRaisesRegex(ValueError, "byte limit"):
            records.unpack(full, max_bytes=128)

    def test_duplicate_json_keys_and_invalid_identity_or_nesting_fail(self):
        value = records.envelope({"case_id": "case"})
        raw = b'{"schema":1,"schema":1,"row":{"case_id":"case"},"teacher_paths":[]}'
        with self.assertRaises(ValueError):
            records.unpack({**value, "payload": base64.b64encode(zlib.compress(raw)).decode()})
        for row in ([], {}, {"root_id": "r", "case_id": "c"}, {"case_id": 1}, {"case_id": "c", "x": float("inf")}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                records.envelope(row)
        nested = {"case_id": "case"}
        for _ in range(66):
            nested["child"] = {"value": nested.get("child", [])}
        with self.assertRaises(ValueError):
            records.envelope(nested)


if __name__ == "__main__":
    unittest.main()
