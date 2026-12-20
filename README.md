# SportsIQ

SportsIQ is a basketball assistant with a command-line interface and a local FastAPI backend. Ask about an NBA rule, a pick-and-roll read, or a shooting statistic. It searches reviewed learning notes, generates a short answer, and checks the claims against the notes it cites.

**Example** · With two minutes left, what happens to the shot clock after a missed shot hits the rim?

| Who rebounds? | Ruling | Supporting note |
| --- | --- | --- |
| Offense | Reset to 14 seconds | `nba-rebound-reset` · Rule 7, IV(d)(1) |
| Defense | New possession with 24 seconds | `nba-defensive-rebound` · Rule 7, IV(c)(1) |

The distinction matters. With 24 seconds or less left in the period, a change of possession normally leaves the shot clock off.

Coverage includes selected 2025–26 provisions from Rules 4, 7, 8, 9, 10 and 12, plus basketball tactics, turnovers and effective field goal percentage. The assistant can abstain when evidence is missing. It has no live scores or historical results feed.

## Quick start

Use Python 3.12 and run commands from the repository root. The default configuration uses OpenAI's `text-embedding-3-small` and `gpt-6-luna`. Configure `OPENAI_API_KEY` in your shell or cloud secrets with access to both models. Indexing, answering, drafting and live evaluation can incur API charges.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python index_notes.py
python rag.py --interactive
```

Try “When starting a dribble after a pivot, when must I release the ball?” Expect a release before lifting the pivot foot, with a Rule 4 reference.

Press Enter on an empty line to exit. Use `python rag.py` for one question. Interactive mode reuses the OpenAI client, BM25 index and local Qdrant connection. Each question stands alone. Exit before reindexing or running another command that opens the same database, then restart to load changes.

For an offline introduction, run `python bm25_search.py` and enter `pivot foot` to inspect keyword matches.

## Run the HTTP API

After indexing, exit the CLI and start one local worker from the project root.

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8765
```

Open [interactive API docs](http://127.0.0.1:8765/docs) or try these requests from a second terminal.

```sh
curl http://127.0.0.1:8765/health
curl -X POST http://127.0.0.1:8765/ask -H 'Content-Type: application/json' -d '{"question":"How long is the standard NBA shot clock?"}'
```

| Route | Behavior |
| --- | --- |
| `GET /health` | Reports readiness and the number of loaded notes. This local check makes no model calls. |
| `POST /ask` | Accepts one trimmed question of 1–2,000 characters. Returns a status, answer, citation IDs, source details and a diagnostic reason. |

An answer has `status: answered` and a null reason. An abstention also returns HTTP 200 and includes a reason such as `out_of_scope`, `no_evidence`, `model_abstained`, `invalid_answer`, `invalid_citation` or `unsupported_claim`. Clients should use the status and reason fields rather than parsing the answer text. Invalid inputs return 422. Model service failures and incomplete reviews return 503.

The API verifies the collection against the approved notes at startup. Concurrent requests share one read-only Qdrant client, a BM25 index and an OpenAI client. Stop the server before indexing, evaluating or opening the same local store from another process. Restart after syncing edits. Multiple worker processes require a separate database service. Keep this unauthenticated development API on localhost. Questions can incur API charges.

## Optional hosted databases

Select free plans when creating projects and verify limits in the provider dashboards. Set variables in the process environment or cloud secrets. SportsIQ also reads the Git-ignored `.env` in the repository root. Process variables take precedence.

In restricted cloud environments, allow outbound HTTPS to the exact Qdrant cluster hostname, the Supabase project hostname and `api.openai.com`. Bind the Qdrant key only to its cluster hostname. If the proxy blocks port 6333, use `https://<cluster-host>:443` after verifying that endpoint supports the Qdrant REST API.

### Qdrant Cloud

Use a dedicated cluster or reserve the `nba_notes` collection for this checkout. Leave both settings unset for local storage. All search, evaluation, indexing and server commands use the same connection settings.

1. Stop local processes using the index. Set `QDRANT_URL` to the HTTPS cluster endpoint including its port and `QDRANT_API_KEY` to a database key with write access for ingestion.
2. Run `python index_notes.py --migrate` to copy an existing synchronized local collection. The command preserves IDs and vectors, skips matching records on retries and refuses conflicting data. It makes no embedding requests.
3. For a fresh start or later changes, `python index_notes.py --sync-cloud` treats the entire JSON as authoritative, including deleting absent records. Run one writer at a time. Stop serving during updates and restart workers together to refresh their cached notes and BM25 index.
4. Use a read-only database key for serving and evaluation. Run `python evaluate.py` and start the API. For local mode, unset both settings and sync the local collection if needed.

### Supabase saved answers

Apply [the SQL migration](supabase/migrations/001_saved_answers.sql) once in a Supabase project with the Data API enabled. Set `SUPABASE_URL` to its HTTPS project URL and `SUPABASE_PUBLISHABLE_KEY` to the publishable key. Keep service-role credentials out of this integration.

Send a Supabase Auth user access token in `Authorization: Bearer <token>`. The database enforces ownership through row-level security. Sign-in occurs outside SportsIQ. Saving is explicit and independent of `/ask`. Bookmarks are user-supplied records and never enter the retrieval corpus.

- `POST /saved` stores a JSON object with `question`, `answer` and `citation_ids`.
- `GET /saved` lists the latest 50 bookmarks for the signed-in user.
- `DELETE /saved/{id}` removes a bookmark owned by the signed-in user.

## How an answer is built

SportsIQ uses retrieval-augmented generation (RAG). The application selects relevant evidence at question time and sends it to the model with the question.

```mermaid
flowchart TD
    PDF[Rulebook PDF] --> Draft[Draft and review decisions]
    Draft --> Notes[Approved JSON notes]
    Notes --> BM[BM25 keyword index]
    Notes --> Sync[Embed new and revised notes]
    Sync --> DB[(Local Qdrant)]
    Q[Question] --> BM
    Q --> Embed[Embed question]
    Embed --> DB
    DB --> Fusion[Reciprocal rank fusion]
    BM --> Fusion
    Fusion --> Evidence[Up to three notes]
    Evidence --> Answer[Model drafts answer]
    Answer --> Check{Valid IDs and supported claims?}
    Check -->|Yes| Show[Answer with sources]
    Check -->|No| Stop[Abstain]
```

BM25 ranks words and phrases. Vector search finds similar meanings by cosine similarity. Reciprocal rank fusion combines positions in both lists. SportsIQ checks cited IDs against the retrieved evidence, then makes one additional model call to assess support for a proposed answer. That review can make mistakes. Missing evidence leads to an abstention, while an incomplete review raises an operational error.

To inspect rankings run `python hybrid_search.py`. Try `--auto-rewrite` to retry when searches disagree or lack results, or `--rewrite` to rewrite first. The optional `--rerank` experiment requires `pip install sentence-transformers` and downloads a cross-encoder. The answer CLI uses the default single retrieval pass.

## Add knowledge from a rulebook

The included notes are ready to index. PDF import is optional. Install Poppler for `pdftotext` (e.g. `brew install poppler` on macOS or `sudo apt install poppler-utils` on Ubuntu). Use a text-based NBA playing rules PDF with the 2025–26 layout.

```sh
# List section IDs locally. Replace this path with your copy.
PDF="/path/to/Official-2025-26-NBA-Playing-Rules.pdf"
python rulebook.py "$PDF"

# Draft a selected section into a new file outside the repository.
python rulebook.py "$PDF" 4:VII --output ../held-ball-review.json
```

1. Select one or more section IDs. Rule 12 uses separate IDs such as `12A:I` and `12B:I`. Listing is local. Drafting sends each selected section to OpenAI for summarization and a second source check.
2. Compare drafts with the [official rulebook](https://official.nba.com/rulebook/). Check each trigger, ruling, exception and cross-reference. Keep one independently worded decision per note. Confirm permission before storing verbatim material.
3. Merge approved entries into [data/nba_notes.json](data/nba_notes.json). Preserve existing IDs when revising. Check the edition, section, URL and verification date. Generated IDs can vary between runs. Resolve overlap with existing notes before importing.
4. Add paired questions to [tests/evaluation_cases.json](tests/evaluation_cases.json). Include the expected citation ID and answer pattern. Use a null citation and pattern for a question that should trigger abstention.
5. Run the checks below. Review the JSON diff before synchronization.

**Synchronization treats the nonempty JSON file as the entire approved collection.** Stable IDs associate notes with Qdrant records. New and changed records are embedded, unchanged records are skipped, then obsolete records are removed. For partial updates use `index_changed()` in Python. Keep the full source file current for the next sync.

## Test a change

```sh
python -m unittest discover -s tests -v
python index_notes.py
python evaluate.py
```

For failed cases, the evaluator lists retrieved IDs, flags missing expected evidence and reports the answer outcome.

The first command runs offline tests with mock responses and an isolated database. The indexer updates the local collection. Live evaluation runs separately, prints answers and citations, and returns a nonzero status on failure. Ordinary questions skip both test suites.

| Signal | How to interpret it |
| --- | --- |
| Expected note in top three | A miss suggests checking note wording, synchronization or search ranking. |
| Failed answer with the expected note present | Inspect the ruling, citation, abstention and possible wording mismatch with the regex. |
| Median words and share within 40 words | Descriptive measures for answered questions. Longer answers can be appropriate for exceptions. |
| Median response time | Time for answered questions with a shared index. Model and network latency vary. |

## Repository map

```text
SportsIQ/
├── README.md
├── requirements.txt             Core Python dependencies
├── data/
│   └── nba_notes.json           Approved learning notes
├── rulebook.py                  PDF section catalog, drafts and source review
├── index_notes.py               Validation and incremental Qdrant sync
├── embeddings.py                OpenAI text embeddings
├── search.py                    Shared JSON loader and word-overlap baseline
├── bm25_search.py               Keyword retrieval
├── vector_search.py             Semantic retrieval
├── hybrid_search.py             Rank fusion and search diagnostics
├── query_rewriting.py           Optional query rewrite
├── rerank.py                    Optional candidate rescoring
├── database.py                 Local and cloud Qdrant configuration
├── saved_answers.py            Supabase bookmark routes
├── supabase/migrations/        Database schema and row-level policies
├── api.py                      HTTP endpoints and shared resource lifecycle
├── rag.py                       Answer CLI and citation checks
├── evaluate.py                  Live regression and retrieval metrics
└── tests/
    ├── test_search.py           Baseline search tests
    ├── test_regression.py       Answer and synchronization checks
    ├── test_cloud.py           Migration and bookmark tests
    ├── test_api.py              Request validation, concurrency and startup checks
    ├── test_batch6.py           PDF parsing and session reuse checks
    ├── evaluation_cases.json    Live prompts and expected results
    ├── rule7_cases.json         Paired shot-clock rulings
    └── retrieval_comparison.json  Earlier search observations
```

Qdrant creates `.qdrant/` locally. If the collection is missing, run `python index_notes.py`. If storage is locked, close the other SportsIQ process using it.
