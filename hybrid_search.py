from openai import OpenAI
from qdrant_client import QdrantClient

from bm25_search import search_bm25, build_index
from vector_search import search_vector
from search import open_json
from index_notes import COLLECTION, DB_PATH
import argparse
from query_rewriting import rewrite_query

def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, note_id in enumerate(ranking, start=1):
            contribution = 1 / (k + rank)
            scores[note_id] = scores.get(note_id, 0.0) + contribution

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def main():
    notes = open_json()

    parser = argparse.ArgumentParser()
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    query = input("Enter a basketball question: ").strip()
    if not query:
        print("Enter a question first.")
        return

    client = OpenAI()
    search_query = rewrite_query(query, client) if args.rewrite else query

    print(f"Original question: {query}")
    if args.rewrite:
        print(f"Search query: {search_query}")

    db = QdrantClient(path=DB_PATH)

    try:
        if not db.collection_exists(COLLECTION):
            print("Run python index_notes.py first")
            return
        
        vector_results = search_vector(query=search_query, db=db, openai_client=client)

    finally:
        db.close()

    bm25_results = search_bm25(query=search_query, notes=notes, retriever=build_index(notes))

    bm25_ids = [note["id"] for note, _ in bm25_results]
    vector_ids = [note_id for note_id, _ in vector_results]

    hybrid_results = reciprocal_rank_fusion([bm25_ids, vector_ids])
    print(hybrid_results)


if __name__ == "__main__":
    main()