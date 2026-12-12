import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from qdrant_client import QdrantClient

from evaluate import load_cases, matches
from index_notes import COLLECTION, index_changed, point_id, sync_notes
from rag import CitationCheck, GroundedAnswer, answer_question
from search import open_json


def completed(parsed):
    return SimpleNamespace(status="completed", output_parsed=parsed)


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.notes = open_json()
        self.client = Mock()
        self.parse = self.client.responses.parse
        self.retrieve = Mock(return_value=[("nba-shot-clock-start", 1), ("nba-efg", 0.5)])
        self.question = "How many seconds are on the standard NBA shot clock?"

    def ask(self):
        return answer_question(self.question, self.retrieve, self.notes, self.client)

    def test_duration_and_review_scope(self):
        answer = GroundedAnswer(status="answered", answer="24 seconds.", citation_ids=["nba-shot-clock-start"])
        self.parse.side_effect = [completed(answer), completed(CitationCheck(supported=True))]
        self.assertEqual(self.ask(), answer)
        review = json.loads(self.parse.call_args.kwargs["input"])
        self.assertEqual([n["id"] for n in review["notes"]], answer.citation_ids)
        self.assertRegex(review["notes"][0]["text"], r"(?i)standard NBA shot clock[^.]*24 seconds")
        self.assertEqual(review["answer"], answer.answer)

    def test_valid_id_with_unsupported_claim(self):
        answer = GroundedAnswer(status="answered", answer="30 seconds.", citation_ids=["nba-shot-clock-start"])
        self.parse.side_effect = [completed(answer), completed(CitationCheck(supported=False))]
        result = self.ask()
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.citation_ids, [])

    def test_invalid_citations_skip_review(self):
        for ids in ([], ["unknown"], ["nba-turnover"]):
            with self.subTest(ids=ids):
                self.parse.reset_mock()
                self.parse.return_value = completed(GroundedAnswer(
                    status="answered", answer="24 seconds.", citation_ids=ids
                ))
                self.assertEqual(self.ask().status, "abstained")
                self.parse.assert_called_once()

    def test_incomplete_review_is_an_operational_error(self):
        answer = GroundedAnswer(status="answered", answer="24 seconds.", citation_ids=["nba-shot-clock-start"])
        self.parse.side_effect = [completed(answer), SimpleNamespace(status="incomplete")]
        with self.assertRaisesRegex(RuntimeError, "Citation review"):
            self.ask()

    def test_no_evidence_or_out_of_scope(self):
        self.retrieve.return_value = []
        self.assertEqual(self.ask().status, "abstained")
        self.question = "NFL scoring?"
        self.assertEqual(self.ask().status, "abstained")
        self.retrieve.assert_called_once()
        self.parse.assert_not_called()

    def test_rule7_pair_rejects_reversed_rulings(self):
        first, second = load_cases()[:2]
        for case, other, ruling in [(first, second, "No."), (second, first, "Yes.")]:
            result = GroundedAnswer(status="answered", answer=ruling, citation_ids=["nba-shot-clock"])
            self.assertTrue(matches(case, result))
            self.assertFalse(matches(other, result))


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.db = QdrantClient(":memory:")
        self.addCleanup(self.db.close)
        self.notes = open_json()
        self.embed = Mock(return_value=[1.0, 0.0])
        sync_notes(self.notes, self.db, self.embed)
        self.embed.reset_mock()

    def test_sync_across_multiple_pages(self):
        extra = [dict(self.notes[0], id=f"extra-{i}") for i in range(260)]
        index_changed(extra, self.db, self.embed)
        self.assertEqual(sync_notes(self.notes, self.db, self.embed), (0, len(extra)))
        self.assertEqual(self.db.count(COLLECTION).count, len(self.notes))

    def test_deletion_and_repeat_sync(self):
        remaining = self.notes[:-1]
        self.assertEqual(sync_notes(remaining, self.db, self.embed), (0, 1))
        self.assertEqual(self.db.retrieve(COLLECTION, [point_id(self.notes[-1])]), [])
        self.assertEqual(sync_notes(remaining, self.db, self.embed), (0, 0))
        self.embed.assert_not_called()

    def test_partial_update_keeps_other_notes(self):
        revised = dict(self.notes[0], text="Revised text")
        self.assertEqual(index_changed([revised], self.db, self.embed), 1)
        self.assertEqual(self.db.count(COLLECTION).count, len(self.notes))

    def test_failed_import_preserves_previous_records(self):
        for invalid in ([], [self.notes[0], self.notes[0]]):
            with self.assertRaises(ValueError):
                sync_notes(invalid, self.db, self.embed)
        self.embed.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            sync_notes([dict(self.notes[0], text="Changed")], self.db, self.embed)
        self.assertEqual(self.db.count(COLLECTION).count, len(self.notes))
