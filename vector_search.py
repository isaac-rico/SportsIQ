from openai import OpenAI
from qdrant_client import QdrantClient

from embeddings import embed_text
from index_notes import COLLECTION, DB_PATH

def search_vector(query, db, openai_client):
    query_vector = embed_text(openai_client, query)
    response = db.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=3,
        with_payload=True,
    )
    results = []
    for point in response.points:
        payload = point.payload
        if payload is None:
            continue

        results.append((payload['id'], point.score))
            
    return results

def main():
    query = input("Enter a basketball question: ").strip()
    if not query:
        print("Enter a question first.")
        return

    db = QdrantClient(path=DB_PATH)
    try:
        if not db.collection_exists(COLLECTION):
            print("Run python index_notes.py first.")
            return

        results = search_vector(query, db, OpenAI())
        for rank, (note_id, score) in enumerate(results, start=1):
            print(f"{rank}. {note_id}  {score:.4f}")
    finally:
        db.close()


if __name__ == "__main__":
    main()