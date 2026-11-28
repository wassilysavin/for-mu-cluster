import json
from pathlib import Path
import unittest

from evaluation import api
from evaluation.explicit_history import explicit_history


def call(name, **arguments):
    return dict(name=name, arguments=arguments)


class ExplicitHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = api()
        source = Path(__file__).resolve().parents[1] / "assets" / "registry.json"
        bundle = json.loads(source.read_bytes())
        cls.registry = cls.model.createRegistry(bundle["knowledge"], bundle["contracts"])

    def setUp(self):
        self.session = self.model.createSession(self.registry, {"dialogueVersion": 2, "sessionId": "history-ab"})

    def commit(self, *calls):
        self.session = self.model.applyModelOutput(
            self.registry, self.session, "Untrusted transcript text mentioning e999.", self.model.encodeCalls(list(calls))
        )
        self.assertEqual(self.session["exchanges"][-1]["outcome"], "committed")

    def test_empty_session_exposes_no_history_references(self):
        self.assertEqual(explicit_history(self.session), {"exchanges": [], "active_pending": [], "focus": []})

    def test_failures_quotes_retry_and_revision_keep_actual_ids(self):
        self.commit(call("explain_purpose", subject="TR"), call("get_units", subject="TR"))
        self.session = self.model.recordProviderFailure(self.registry, self.session, "Failed request", "context_overflow")
        self.commit(call("retry_exchange", target="e2"), call("explain_purpose", subject="TR"))
        self.commit(call("repeat_exchange", target="e2"))
        self.commit(call("repeat_answer", target="t1.c2"))
        self.commit(call("explain_purpose", subject="default_hrf.t", _replace="t1.c1"))
        self.session = self.model.applyModelOutput(self.registry, self.session, "Malformed answer", "Untrusted raw output")

        index = explicit_history(self.session)
        entries = index["exchanges"]
        self.assertEqual([entry["id"] for entry in entries], [f"e{i}" for i in range(1, 8)])
        self.assertEqual([part["answer_id"] for part in entries[0]["parts"]], ["t1.c1", "t1.c2"])
        self.assertEqual(entries[1], {"id": "e2", "outcome": "provider_error", "parts": [], "error_code": "context_overflow"})
        self.assertEqual(entries[2]["retried_exchange_id"], "e2")
        self.assertEqual(entries[2]["parts"][0]["answer_id"], "t2.c1")
        self.assertEqual(entries[3]["parts"], [{"kind": "replayed_exchange", "exchange_id": "e2"}])
        self.assertEqual(entries[4]["parts"][0]["repeats"], "t1.c2")
        self.assertEqual(entries[5]["parts"][0]["revises"], "t1.c1")
        self.assertEqual(entries[5]["parts"][0]["arguments"], {"subject": "default_hrf.t"})
        self.assertEqual(entries[6]["outcome"], "error")
        self.assertEqual(entries[6]["parts"], [])
        self.assertNotIn("Untrusted", self.model.js_json(index))
        self.assertNotIn("e999", self.model.js_json(index))

    def test_active_pending_excludes_resolved_and_cancelled_items(self):
        self.commit(
            call("get_units", _clarify=True, _each="subject"),
            call("explain_purpose", subject="TR"),
            call("get_default_value", _clarify=True),
        )
        original = explicit_history(self.session)
        self.assertEqual(
            [part["kind"] for part in original["exchanges"][0]["parts"]],
            ["clarification", "answer", "clarification"],
        )
        self.assertEqual(
            [(item["id"], item["exchange_id"], item["mode"]) for item in original["active_pending"]],
            [("t1.p1", "e1", "each"), ("t1.p2", "e1", "one")],
        )
        self.commit(
            call("get_units", subject="TR", _resolve="t1.p1"),
            call("get_units", subject="default_hrf.t", _resolve="t1.p1"),
        )
        index = explicit_history(self.session)
        self.assertEqual([item["id"] for item in index["active_pending"]], ["t1.p2"])
        self.assertEqual([p["resolves"] for p in index["exchanges"][1]["parts"]], ["t1.p1", "t1.p1"])
        self.commit(call("cancel_pending", target="t1.p2"))
        index = explicit_history(self.session)
        self.assertEqual(index["active_pending"], [])
        self.assertEqual(index["exchanges"][2]["parts"], [{"kind": "cancellation", "pending_id": "t1.p2"}])
        self.assertEqual(index["exchanges"][0], original["exchanges"][0])
        self.assertEqual(index["focus"], self.session["semantic"]["focus"])


if __name__ == "__main__":
    unittest.main()
