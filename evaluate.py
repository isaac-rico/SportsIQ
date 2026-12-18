"""Run the opt-in live evaluation from the repository root after indexing."""

import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter

from openai import OpenAI
from qdrant_client import QdrantClient

import rag
from bm25_search import build_index
from hybrid_search import retrieve_ranked_notes
from index_notes import DB_PATH
from search import open_json


def load_cases():
    cases = []
    for name in ("rule7_cases", "evaluation_cases"):
        cases.extend(json.loads(Path(f"tests/{name}.json").read_text(encoding="utf-8")))
    return cases


def matches(case, result):
    if case["citation_id"] is None:
        return result.status == "abstained" and not result.citation_ids
    return (
        result.status == "answered"
        and case["citation_id"] in result.citation_ids
        and re.search(case["pattern"], result.answer, re.IGNORECASE) is not None
    )


def main():
    notes = open_json()
    index = build_index(notes)
    client = OpenAI()
    db = QdrantClient(path=DB_PATH)

    top_ids = set()

    def retrieve(question):
        ranking, _ = retrieve_ranked_notes(question, notes, index, db, client)
        top_ids.update(note_id for note_id, _ in ranking[:3])
        return ranking

    cases = load_cases()
    failures = 0
    durations = []
    words = []
    hits = []
    try:
        for case in cases:
            top_ids.clear()
            start = perf_counter()
            result, reason = rag.answer_with_reason(case["question"], retrieve, notes, client)
            elapsed = perf_counter() - start
            if result.status == "answered":
                durations.append(elapsed)
                words.append(len(result.answer.split()))
            if case["citation_id"]:
                hits.append(case["citation_id"] in top_ids)
            passed = matches(case, result)
            if not passed:
                failures += 1
            print("PASS" if passed else "FAIL", f"{elapsed:.2f}s", case["question"])
            print(result.answer, result.citation_ids, flush=True)
            if not passed:
                if case["citation_id"] and case["citation_id"] not in top_ids:
                    print("Expected note missing from retrieval")
                print("Outcome:", reason or "answer or citation mismatch", "Retrieved:", sorted(top_ids))
    finally:
        db.close()
    print(f"{len(cases) - failures}/{len(cases)} passed")
    if hits:
        print(f"Expected note in top three: {sum(hits)}/{len(hits)}")
    if durations:
        print(f"Median answer length: {median(words):g} words")
        print(f"Answers within 40 words: {sum(w <= 40 for w in words)}/{len(words)}")
        print(f"Median answered question: {median(durations):.2f}s")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
