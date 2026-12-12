# SportsIQ

my wip RAG app for sports terminology + methodology

### Rule notes

Keep approved, independently worded explanations in `data/nba_notes.json`.
Keep each decision and its exception together. Retain the note ID on revisions.
Use `category` = `rule`, `source_type` = `original_learning_note`, the official
`reference_url` and `reference_section`, and the ISO date of the actual
source check in `verified_on`. Record the edition if the provision identifies one.
Store verbatim material only after confirming permission for the intended use.
Run `python index_notes.py` after review to index new and changed notes.

### Index synchronization and regression checks

Run commands from the repository root. The indexer treats the nonempty JSON
file as the full approved collection. It removes stale points after successful
updates. For partial imports use `index_changed()`, which only upserts.

- `python -m unittest discover -s tests -v` runs offline checks with mock
  model responses and an isolated in-memory index.
- After changing notes, run `python index_notes.py` before the live evaluation.
- `python evaluate.py` runs the paired Rule 7 cases and the other evaluation
  cases against the local index and OpenAI. It uses paid API calls, prints
  answers and citations, and exits with a nonzero status on failures.
  Check failures for alternate phrasing because the scorer uses answer
  patterns, expected citation IDs, and abstention status.

Run these tests explicitly after code or content changes. Normal questions
and indexing skip the suites. Each proposed answer with valid citation IDs
gets one additional model call to check support against the cited notes.
Unsupported answers trigger abstention. An incomplete review raises an error.
