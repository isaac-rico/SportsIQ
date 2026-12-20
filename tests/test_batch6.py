import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import rag
from rulebook import Decision, Drafts, draft, sections


class RulebookTests(unittest.TestCase):
    def test_split_parts_and_ignore_index_comments_and_footers(self):
        catalog = sections("""Section I – Team  15
        RULE NO. 12—FOULS
        A. Technical Foul
        Section I—Timeouts
        First part
        - 39 -
        B. Personal Foul
        Section I—Types
        Second part
        COMMENTS ON THE RULES
        More""")
        self.assertEqual(list(catalog), ["12A:I", "12B:I"])
        self.assertEqual(catalog["12A:I"].splitlines(), ["Section I—Timeouts", "First part"])
        self.assertTrue(catalog["12B:I"].endswith("Second part"))

    def test_missing_or_duplicate_sections(self):
        for source in ("", "RULE NO. 1—Court\nSection I—A\nSection I—B"):
            with self.assertRaises(ValueError):
                sections(source)

    def test_reject_failed_source_review(self):
        client = MagicMock()
        decision = Decision(slug="test", title="Test", text="Test claim")
        client.responses.parse.side_effect = [
            SimpleNamespace(status="completed", output_parsed=Drafts(decisions=[decision])),
            SimpleNamespace(status="completed", output_parsed=rag.CitationCheck(supported=False)),
        ]
        with self.assertRaisesRegex(ValueError, "Source check"):
            draft(client, "4:VIII", "Pivot", "2025-26")


class SessionTests(unittest.TestCase):
    @patch("rag.print_answer")
    @patch("rag.OpenAI")
    @patch("rag.open_database")
    @patch("rag.build_index")
    @patch("rag.retrieve_ranked_notes", return_value=([], {}))
    def test_reuse_and_close(self, retrieve, build, db, client, display):
        with patch("sys.argv", ["rag.py", "--interactive"]), patch(
            "builtins.input", side_effect=["First?", "Second?", ""]
        ):
            rag.main()
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(display.call_count, 2)
        build.assert_called_once()
        db.assert_called_once()
        db.return_value.close.assert_called_once()


class EvaluationTests(unittest.TestCase):
    def test_intentional_kick_ruling_without_yes_prefix(self):
        from evaluate import load_cases, matches

        case = next(c for c in load_cases() if c["question"] == "Is intentionally kicking the ball a violation?")
        result = rag.GroundedAnswer(
            status="answered",
            answer="Intentionally kicking the ball is a violation.",
            citation_ids=["nba-kick"],
        )
        self.assertTrue(matches(case, result))
        result.answer = "Intentionally kicking the ball is not a violation."
        self.assertFalse(matches(case, result))
