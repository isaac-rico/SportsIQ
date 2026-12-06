from sentence_transformers import CrossEncoder

def rerank_candidates(question, hybrid_results, notes, model):
    if not hybrid_results:
        return []

    notes_by_id = {note["id"]: note for note in notes}
    candidate_ids = []
    pairs = []

    for note_id, _ in hybrid_results:
        note = notes_by_id[note_id]
        candidate_ids.append(note_id)
        pairs.append((question, f"{note['title']}\n{note['text']}"))

    scores = model.predict(pairs)
    ranked = [
        (note_id, float(score))
        for note_id, score in zip(candidate_ids, scores, strict=True)
    ]
    return sorted(ranked, key=lambda result: result[1], reverse=True)
