"""Read-only SportsIQ HTTP API with one search index per process."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient

from bm25_search import build_index
from hybrid_search import retrieve_ranked_notes
from index_notes import COLLECTION, DB_PATH, point_id, validate
from rag import GroundedAnswer, answer_with_reason
from search import open_json


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    id: str
    title: str
    reference_section: str | None = None
    reference_url: str | None = None


class Answer(GroundedAnswer):
    reason: str | None
    sources: list[Source]


def check_index(db, notes):
    error = "Run python index_notes.py before starting the API."
    if not notes or not db.collection_exists(COLLECTION):
        raise RuntimeError(error)
    expected = {point_id(note): note for note in notes}
    if db.count(COLLECTION, exact=True).count != len(expected):
        raise RuntimeError(error)
    records = db.retrieve(COLLECTION, list(expected), with_payload=True, with_vectors=False)
    if {record.id: record.payload for record in records} != expected:
        raise RuntimeError(error)


@asynccontextmanager
async def lifespan(app: FastAPI):
    notes = open_json()
    validate(notes)
    db = QdrantClient(path=DB_PATH)
    try:
        check_index(db, notes)
        index = build_index(notes)
        sources = {note["id"]: Source.model_validate(note) for note in notes}
        with OpenAI(timeout=30, max_retries=1) as client:
            def retrieve(query):
                ranking, _ = retrieve_ranked_notes(query, notes, index, db, client)
                return ranking

            yield dict(notes=notes, sources=sources, client=client, retrieve=retrieve)
    finally:
        db.close()


app = FastAPI(title="SportsIQ", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ready", "notes": len(request.state.notes)}


@app.post("/ask")
def ask(body: Question, request: Request) -> Answer:
    state = request.state
    try:
        result, reason = answer_with_reason(
            body.question, state.retrieve, state.notes, state.client
        )
    except (OpenAIError, ValidationError, RuntimeError) as exc:
        raise HTTPException(503, "Unable to complete the question. Try again later.") from exc
    return Answer(
        **result.model_dump(),
        reason=reason,
        sources=[state.sources[key] for key in result.citation_ids],
    )
