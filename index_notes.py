from datetime import date
from uuid import NAMESPACE_URL, uuid5

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from embeddings import embed_text
from search import open_json

COLLECTION = "nba_notes"
DB_PATH = ".qdrant"


def validate(notes):
    seen = set()
    for note in notes:
        note_id = note["id"]
        if not isinstance(note_id, str) or not note_id.strip() or note_id in seen:
            raise ValueError(f"Missing or duplicate note ID: {note_id!r}")
        seen.add(note_id)
        if note.get("category") == "rule":
            if note.get("source_type") != "original_learning_note":
                raise ValueError(f"{note_id}: expected an original learning note")
            if not note.get("reference_section", "").strip() or not note.get("reference_url", "").startswith("https://"):
                raise ValueError(f"{note_id}: missing provision reference")
            date.fromisoformat(note["verified_on"])


def point_id(note):
    return str(uuid5(NAMESPACE_URL, f"sportsiq:{note['id']}"))


def index_changed(notes, db, embed):
    validate(notes)
    entries = {point_id(note): note for note in notes}
    existing = {}
    if entries and db.collection_exists(COLLECTION):
        existing = {point.id: point.payload for point in db.retrieve(COLLECTION, list(entries))}
    points = [
        PointStruct(id=key, vector=embed(f"{note['title']}\n{note['text']}"), payload=note)
        for key, note in entries.items() if existing.get(key) != note
    ]
    if points:
        if not db.collection_exists(COLLECTION):
            db.create_collection(COLLECTION, vectors_config=VectorParams(
                size=len(points[0].vector), distance=Distance.COSINE))
        db.upsert(COLLECTION, points=points)
    return len(points)


def sync_notes(notes, db, embed):
    """Synchronize a complete snapshot. Partial updates use index_changed."""
    if not isinstance(notes, list) or not notes:
        raise ValueError("Expected a nonempty list of approved notes.")
    changed = index_changed(notes, db, embed)
    keep = {point_id(note) for note in notes}
    stale = []
    offset = None
    while True:
        page, offset = db.scroll(
            COLLECTION, offset=offset, limit=256, with_payload=False, with_vectors=False
        )
        stale.extend(point.id for point in page if point.id not in keep)
        if offset is None:
            break
    if stale:
        db.delete(COLLECTION, points_selector=stale, wait=True)
    return changed, len(stale)


def main():
    client = OpenAI()
    db = QdrantClient(path=DB_PATH)
    try:
        count, removed = sync_notes(open_json(), db, lambda text: embed_text(client, text))
        print(f"Indexed {count} new or changed notes. Removed {removed} stale records.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
