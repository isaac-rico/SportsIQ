from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"

def embed_text(client: OpenAI, text: str) -> list[float]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


if __name__ == "__main__":
    from search import open_json

    note = open_json()[0]
    vector = embed_text(OpenAI(), f"{note['title']}\n{note['text']}")
    print(f"{note['id']}: {len(vector)} dimensions")

