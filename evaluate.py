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

    def retrieve(question):
        ranking, _ = retrieve_ranked_notes(question, notes, index, db, client)
        return ranking

    cases = load_cases()
    failures = 0
    durations = []
    try:
        for case in cases:
            start = perf_counter()
            result = rag.answer_question(case["question"], retrieve, notes, client)
            elapsed = perf_counter() - start
            if result.status == "answered":
                durations.append(elapsed)
            passed = matches(case, result)
            if not passed:
                failures += 1
            print("PASS" if passed else "FAIL", f"{elapsed:.2f}s", case["question"])
            print(result.answer, result.citation_ids, flush=True)
    finally:
        db.close()
    print(f"{len(cases) - failures}/{len(cases)} passed")
    if durations:
        print(f"Median answered question: {median(durations):.2f}s")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
