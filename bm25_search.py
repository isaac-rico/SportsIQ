import re
import bm25s

from search import open_json

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())

def build_index(notes):
    corpus_tokens = []
    for note in notes:
        note_text = f"{note['title']}\n{note['text']}"
        corpus_tokens.append(tokenize(note_text))

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)
    return retriever

def search_bm25(query, notes, retriever):
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scores = retriever.get_scores(query_tokens)
    results = []

    for note, score in zip(notes, scores):
        if score > 0:
            results.append((note, float(score)))

    results.sort(key=lambda result: result[1], reverse=True)
    return results

def main():
    notes = open_json()
    retriever = build_index(notes)
    query = input("Enter a basketball question: ")
    results = search_bm25(query, notes, retriever)

    if not results:
        print("No note found.")
        return

    for rank, (note, score) in enumerate(results, start=1):
        print(f"{rank}. {note['id']}  {score:.4f}")


if __name__ == "__main__":
    main()