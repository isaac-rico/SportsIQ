import argparse
import math
from contextlib import closing
from datetime import date
from uuid import NAMESPACE_URL, uuid5

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from database import DB_PATH, cloud_settings, open_database
from embeddings import embed_text
from search import open_json

COLLECTION = "nba_notes"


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


def same_direction(first, second):
    # Qdrant normalizes cosine vectors on upload, including on a migration retry.
    a, b = math.hypot(*first), math.hypot(*second)
    if not a or not b or len(first) != len(second):
        return False
    return all(abs(x / a - y / b) < 1e-6 for x, y in zip(first, second))


def copy_index(source, destination, notes):
    """Copy a validated snapshot, refusing to overwrite conflicting remote records."""
    validate(notes)
    check_index(source, notes)
    ids = [point_id(note) for note in notes]
    records = source.retrieve(COLLECTION, ids, with_vectors=True, with_payload=True)
    params = source.get_collection(COLLECTION).config.params.vectors
    if not destination.collection_exists(COLLECTION):
        destination.create_collection(
            COLLECTION, vectors_config=params
        )
    else:
        remote = destination.get_collection(COLLECTION).config.params.vectors
        if not isinstance(remote, VectorParams) or (remote.size, remote.distance) != (params.size, params.distance):
            raise ValueError("Incompatible destination vector configuration.")
    stored = destination.retrieve(COLLECTION, ids, with_vectors=True, with_payload=True)
    existing = {record.id: record for record in stored}
    if destination.count(COLLECTION, exact=True).count != len(existing):
        raise ValueError("Destination contains unrelated records.")
    missing = []
    for record in records:
        previous = existing.get(record.id)
        if previous is None:
            missing.append(PointStruct(id=record.id, vector=record.vector, payload=record.payload))
        elif previous.payload != record.payload or not same_direction(previous.vector, record.vector):
            raise ValueError("Destination differs from the local snapshot.")
    if missing:
        destination.upsert(COLLECTION, points=missing, wait=True)
    check_index(destination, notes)
    return len(missing)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--migrate", action="store_true", help="Copy local vectors to Qdrant Cloud")
    mode.add_argument("--sync-cloud", action="store_true", help="Sync the complete cloud collection")
    args = parser.parse_args()
    if bool(cloud_settings()) != (args.migrate or args.sync_cloud):
        parser.error("Cloud writes require Qdrant credentials and --migrate or --sync-cloud.")
    notes = open_json()
    with closing(open_database()) as db:
        if args.migrate:
            with closing(QdrantClient(path=DB_PATH)) as local:
                print(f"Copied {copy_index(local, db, notes)} points.")
            return
        with OpenAI() as client:
            count, removed = sync_notes(notes, db, lambda text: embed_text(client, text))
        print(f"Indexed {count} new or changed notes. Removed {removed} stale records.")


if __name__ == "__main__":
    main()
