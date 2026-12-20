import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from api import app, check_index
from index_notes import sync_notes
from rag import CitationCheck, GroundedAnswer
from search import open_json


class ApiTests(unittest.TestCase):
    def setUp(self):
        notes = open_json()
        db = QdrantClient(":memory:")
        sync_notes(notes, db, lambda text: [1., 0.])
        self.enterContext(patch("api.open_database", return_value=db))
        client = self.enterContext(patch("api.OpenAI")).return_value.__enter__.return_value
        client.embeddings.create.return_value.data = [SimpleNamespace(embedding=[1., 0.])]
        self.parse = client.responses.parse
        self.http = self.enterContext(TestClient(app))

    def test_health_and_validation(self):
        self.assertEqual(self.http.get("/health").json()["notes"], len(open_json()))
        for invalid in ("  ", "x" * 2001, None, 42):
            response = self.http.post("/ask", json={"question": invalid})
            self.assertEqual(response.status_code, 422)
        self.parse.assert_not_called()

    def test_scope(self):
        answer = self.http.post("/ask", json={"question": "NFL scoring?"}).json()
        self.assertEqual(answer["reason"], "out_of_scope")
        self.assertEqual(answer["sources"], [])
        self.parse.assert_not_called()

    def test_operational_failure(self):
        self.parse.side_effect = RuntimeError("private upstream details")
        response = self.http.post("/ask", json={"question": "Turnover?"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)

    def test_review_and_generation_reasons(self):
        ranking = ([("nba-turnover", 1)], {})
        with patch("api.retrieve_ranked_notes", return_value=ranking):
            proposed = GroundedAnswer(status="answered", answer="Unsupported", citation_ids=["nba-turnover"])
            self.parse.side_effect = [
                SimpleNamespace(status="completed", output_parsed=None),
                SimpleNamespace(status="completed", output_parsed=proposed),
                SimpleNamespace(status="completed", output_parsed=CitationCheck(supported=False)),
            ]
            for reason in ("model_abstained", "unsupported_claim"):
                result = self.http.post("/ask", json={"question": "Turnover?"}).json()
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["sources"], [])

    def test_no_evidence_and_unknown_citation(self):
        with patch("api.retrieve_ranked_notes", return_value=([], {})):
            response = self.http.post("/ask", json={"question": "A question?"})
            self.assertEqual(response.json()["reason"], "no_evidence")
            self.parse.assert_not_called()

        proposed = GroundedAnswer(status="answered", answer="Claim", citation_ids=["missing"])
        self.parse.return_value = SimpleNamespace(status="completed", output_parsed=proposed)
        response = self.http.post("/ask", json={"question": "Turnover?"})
        self.assertEqual(response.json()["reason"], "invalid_citation")
        self.assertEqual(response.json()["sources"], [])
        self.parse.assert_called_once()

    def test_concurrent_questions(self):
        barrier = Barrier(4, timeout=10)

        def respond(**kwargs):
            if kwargs["text_format"] is CitationCheck:
                parsed = CitationCheck(supported=True)
            else:
                data = json.loads(kwargs["input"])
                barrier.wait()
                parsed = GroundedAnswer(
                    status="answered", answer=data["question"], citation_ids=[data["notes"][0]["id"]]
                )
            return SimpleNamespace(status="completed", output_parsed=parsed)

        self.parse.side_effect = respond
        questions = ["Pivot", "Shot clock", "Turnover", "Defensive rebound"]
        with ThreadPoolExecutor(4) as pool:
            responses = pool.map(lambda q: self.http.post("/ask", json={"question": q}), questions)
            for question, response in zip(questions, responses):
                result = response.json()
                self.assertEqual(result["answer"], question)
                self.assertEqual(result["sources"][0]["id"], result["citation_ids"][0])
                self.assertIsNone(result["reason"])


class StartupTests(unittest.TestCase):
    def test_missing_and_stale_index(self):
        notes = open_json()
        db = QdrantClient(":memory:")
        self.addCleanup(db.close)
        with self.assertRaisesRegex(RuntimeError, "index_notes"):
            check_index(db, notes)
        sync_notes(notes, db, lambda text: [1., 0.])
        notes[0]["text"] = "A new revision"
        with self.assertRaisesRegex(RuntimeError, "index_notes"):
            check_index(db, notes)
