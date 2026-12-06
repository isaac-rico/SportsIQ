import unittest

from search import open_json, search_notes

class SearchNotesTests(unittest.TestCase):
    def test_definition_phrase_ranks_turnover_first(self):
        notes = open_json()
        results = search_notes("intercepts a pass", notes)

        self.assertTrue(results, "Expected at least one matching note")
        best_note, _ = results[0]
        self.assertEqual(best_note["id"], "nba-turnover")

    def test_definition_phrase_ranks_shot_clock_first(self):
        notes = open_json()
        results = search_notes("shot clock", notes)

        self.assertTrue(results, "Expected at least one matching note")
        best_note, _ = results[0]
        self.assertEqual(best_note["id"], "nba-shot-clock")

    def test_definition_phrase_ranks_turnover_question(self):
        notes = open_json()
        results = search_notes("What happens when a defender steals a ball?", notes)

        self.assertTrue(results, "Expected at least one matching note")
        best_note, _ = results[0]
        self.assertEqual(best_note["id"], "nba-turnover")

    def test_dunk_returns_no_matches(self):
        notes = open_json()
        self.assertEqual(search_notes("dunk", notes), [])

    def test_blank_returns_no_matches(self):
        notes = open_json()
        self.assertEqual(search_notes("", notes), [])

