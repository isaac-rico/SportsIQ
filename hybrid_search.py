from openai import OpenAI
from qdrant_client import QdrantClient


from bm25_search import search_bm25, build_index
from vector_search import search_vector
from search import open_json
from index_notes import COLLECTION, DB_PATH
import argparse
from query_rewriting import rewrite_query
from rerank import rerank_candidates

# moved out of main to its own function
def run_hybrid_pass(query, notes, bm25_index, db, client): 
    bm25_results = search_bm25(query, notes, bm25_index)
    vector_results = search_vector(query, db, client)

    bm25_ids = [note["id"] for note, _ in bm25_results]
    vector_ids = [note_id for note_id, _ in vector_results]
    fused = reciprocal_rank_fusion([bm25_ids, vector_ids])
    return bm25_ids, vector_ids, fused

def should_rewrite(query, notes, bm25_ids, vector_ids):
    normalized = query.strip().casefold()
    if any(note["title"].strip().casefold() == normalized for note in notes):
        return False

    if not bm25_ids or not vector_ids:
        return True

    return bm25_ids[0] != vector_ids[0]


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
    rewrite_mode = parser.add_mutually_exclusive_group()
    rewrite_mode.add_argument("--rewrite", action="store_true")
    rewrite_mode.add_argument("--auto-rewrite", action="store_true")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    query = input("Enter a basketball question: ").strip()
    if not query:
        print("Enter a question first.")
        return

    # print(f"Original question: {query}")
    # if args.rewrite:
    #     print(f"Search query: {search_query}")

    client = OpenAI()
    db = QdrantClient(path=DB_PATH)
    bm25_index = build_index(notes)

    try:
        if not db.collection_exists(COLLECTION):
            print("Run python index_notes.py first")
            return

        search_query = rewrite_query(query, client) if args.rewrite else query
        bm25_ids, vector_ids, hybrid_results = run_hybrid_pass(
            search_query, notes, bm25_index, db, client
        )

        if args.auto_rewrite:
            if not should_rewrite(query, notes, bm25_ids, vector_ids):
                print("Luna skipped.")
            else:
                rewritten = rewrite_query(query, client)

                if rewritten == query:
                    print("Luna called, original query kept.")
                else:
                    print("Luna called, query rewritten.")
                    search_query = rewritten
                    bm25_ids, vector_ids, hybrid_results = run_hybrid_pass(
                        search_query, notes, bm25_index, db, client
                    )
    finally:
        db.close()

    print(f"Query: {search_query}")
    print(hybrid_results)

    if args.rerank:
        from sentence_transformers import CrossEncoder
        
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")
        reranked = rerank_candidates(query, hybrid_results, notes, model)
        print(f"Reranked results: {reranked}")

if __name__ == "__main__":
    main()