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
