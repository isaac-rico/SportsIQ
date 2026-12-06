from openai import OpenAI, APIError

REWRITE_MODEL = "gpt-6-luna"

def rewrite_query(query:str, client:OpenAI) -> str:
    try:
        response = client.responses.create(
            model= REWRITE_MODEL,
            instructions=(
                "Turn the input into one short search phrase for an NBA knowledge base. "
                "Use NBA basketball as the default context for ambiguous wording. "
                "Preserve any explicitly named sport or league. "
                "Leave clearly unrelated questions unchanged. "
                "Translate sports slang into standard terms when helpful. "
                "For a rewrite, return only a plain-text search phrase. "
                "Do not answer the question or add explanations or Markdown. "
                "Example input: How much time is left to get a shot off? "
                "Example output: NBA shot clock time remaining"
            ),
            input=query,
            max_output_tokens=64,
            reasoning={"effort": "none"}
        )
    except APIError:
        return query

    if response.status != "completed":
        return query

    return response.output_text.strip() or query