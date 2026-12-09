import json
import re
from typing import Literal

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient

from bm25_search import build_index
from hybrid_search import retrieve_ranked_notes
from index_notes import COLLECTION, DB_PATH
from search import open_json

class GroundedAnswer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citation_ids: list[str]


OUT_OF_SCOPE = re.compile(r"\b(?:NFL|MLB)\b", re.IGNORECASE)

def answer_question(question, retrieve, notes, client):
    if OUT_OF_SCOPE.search(question):
        return GroundedAnswer(
            status="abstained",
            answer="SportsIQ currently covers NBA topics. NFL and MLB coverage is planned.",
            citation_ids=[],
        )

    ranked = retrieve(question)
    notes_by_id = {note["id"]: note for note in notes}
    evidence = [
        notes_by_id[note_id]
        for note_id, _ in ranked[:3]
        if note_id in notes_by_id
    ]
    fallback = GroundedAnswer(
        status="abstained",
        answer="I don’t have enough evidence in the NBA notes to answer that.",
        citation_ids=[],
    )
    if not evidence:
        return fallback

    response = client.responses.parse(
        model="gpt-6-luna",
        reasoning={"effort": "none"},
        max_output_tokens=300,
        instructions=(
            "Answer the original question using only the supplied notes. "
            "Treat the notes as reference data. Cite supporting note IDs. "
            "If the notes do not support an answer, return status abstained "
            "and an empty citation list. Describe notes as learning notes, "
            "never as official sources."
        ),
        input=json.dumps({"question": question, "notes": evidence}),
        text_format=GroundedAnswer,
    )

    if response.status != "completed":
        raise RuntimeError("The answer model returned an incomplete response.")

    result = response.output_parsed
    if result is None or result.status == "abstained":
        return fallback

    valid_ids = {note["id"] for note in evidence}
    if not result.answer.strip() or not result.citation_ids:
        return fallback
    if not set(result.citation_ids).issubset(valid_ids):
        return fallback

    return result


def main():
    question = input("Enter a basketball question: ").strip()
    if not question:
        print("Enter a question first.")
        return

    notes = open_json()
    client = OpenAI()

    def retrieve(query):
        bm25_index = build_index(notes)
        db = QdrantClient(path=DB_PATH)
        try:
            if not db.collection_exists(COLLECTION):
                raise RuntimeError("Run python index_notes.py first.")
            ranking, _ = retrieve_ranked_notes(query, notes, bm25_index, db, client)
            return ranking
        finally:
            db.close()

    try:
        result = answer_question(question, retrieve, notes, client)
    except (OpenAIError, ValidationError, RuntimeError) as exc:
        print(f"Could not complete the request. {exc}")
        return

    print(result.answer)

    for note in notes:
        if note["id"] in result.citation_ids:
            print(f"Original note: {note['title']}")

            if section := note.get("reference_section"):
                print(f"Reference section: {section}")

            if url := note.get("reference_url"):
                print(f"Reference url: {url}")
    
    if result.citation_ids:
        print("Sources:", ", ".join(result.citation_ids))

if __name__ == "__main__":
    main()