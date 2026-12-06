from uuid import NAMESPACE_URL, uuid5

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from embeddings import embed_text
from search import open_json

COLLECTION = "nba_notes"
DB_PATH = ".qdrant"

def main():
    openai_client = OpenAI()
    points = []

    for note in open_json():
        vector = embed_text(openai_client, f"{note['title']}\n{note['text']}") # vector embed
        points.append(
            PointStruct(
                id = str(uuid5(NAMESPACE_URL, f"sportsiq:{note['id']}")),
                vector = vector,
                payload = note
            )
        )

    db = QdrantClient(path=DB_PATH)
    try:
        if not db.collection_exists(COLLECTION):
            db.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(
                    size=len(points[0].vector),
                    distance=Distance.COSINE
                ),
            )

        db.upsert(collection_name=COLLECTION, points=points)
        print(f"Stored points: {db.count(collection_name=COLLECTION, exact=True).count}")
    finally:
        db.close()

if __name__ == "__main__":
    main()