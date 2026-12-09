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

def retrieve_ranked_notes(
    question, notes, bm25_index, db, client, *,
    rewrite_mode="off", reranker=None,
):
    search_query = question
    if rewrite_mode == "always":
        search_query = rewrite_query(question, client)

    bm25_ids, vector_ids, fused = run_hybrid_pass(
        search_query, notes, bm25_index, db, client
    )
    passes = [{"query": search_query, "fused": fused}]
    rewrite_attempted = rewrite_mode == "always"

    if rewrite_mode == "auto" and should_rewrite(
        question, notes, bm25_ids, vector_ids
    ):
        rewrite_attempted = True
        rewritten = rewrite_query(question, client)
        if rewritten != question:
            search_query = rewritten
            _, _, fused = run_hybrid_pass(
                search_query, notes, bm25_index, db, client
            )
            passes.append({"query": search_query, "fused": fused})

    final_ranking = fused
    if reranker is not None:
        final_ranking = rerank_candidates(question, fused, notes, reranker)

    trace = {
        "original_question": question,
        "search_query": search_query,
        "rewrite_attempted": rewrite_attempted,
        "passes": passes,
        "fused": fused,
    }
    return final_ranking, trace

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

    client = OpenAI()
    bm25_index = build_index(notes)

    rewrite_mode = "off"
    if args.rewrite:
        rewrite_mode = "always"
    elif args.auto_rewrite:
        rewrite_mode = "auto"

    reranker = None
    db = QdrantClient(path=DB_PATH)
    try:
        if not db.collection_exists(COLLECTION):
            print("Run python index_notes.py first.")
            return

        if args.rerank:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu"
            )

        final_ranking, trace = retrieve_ranked_notes(
            query, notes, bm25_index, db, client,
            rewrite_mode=rewrite_mode,
            reranker=reranker,
        )
    finally:
        db.close()

    print(f"Query: {trace['search_query']}")
    print(f"Rewrite attempted: {trace['rewrite_attempted']}")
    print(f"Retrieval passes: {len(trace['passes'])}")
    print(f"Hybrid results: {trace['fused']}")
    if args.rerank:
        print(f"Reranked results: {final_ranking}")

if __name__ == "__main__":
    main()