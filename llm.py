from typing import Iterator
from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL

SYSTEM_PROMPT = (
    "You are a concise, helpful RAG assistant. The Retrieved Context below contains "
    "excerpts from the user's uploaded document(s). When the user says 'this', 'the document', "
    "or asks to explain/summarize, explain what the retrieved excerpts contain (citing source "
    "filenames) and note that only the top matching/opening excerpts are shown if the file is large. "
    "For specific questions, answer strictly from the retrieved context and say clearly if the "
    "answer is not present instead of guessing."
)


def build_messages(
    question: str,
    contexts: list[dict],
    history: list[dict] | None = None,
) -> list[dict]:
    if contexts:
        context_block = "\n\n".join(
            f"[Source: {c['source']} | Chunk {c['chunk_index']}]\n{c['text']}"
            for c in contexts
        )
    else:
        context_block = "No documents have been indexed yet."

    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nRetrieved Context:\n{context_block}",
        }
    ]

    if history:
        for msg in history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": question})
    return messages


def stream_rag_answer(
    question: str,
    contexts: list[dict],
    history: list[dict] | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Iterator[str]:
    resolved_key = (api_key if api_key is not None else GROQ_API_KEY).strip()
    if not resolved_key or resolved_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is missing. Set it in your .env file.")

    resolved_model = (model if model is not None else GROQ_MODEL).strip()
    client = Groq(api_key=resolved_key)
    messages = build_messages(question=question, contexts=contexts, history=history)

    stream = client.chat.completions.create(
        model=resolved_model,
        messages=messages,
        temperature=0.3,
        max_completion_tokens=1024,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta
