import argparse
from pathlib import Path

from config import CHUNK_OVERLAP, CHUNK_SIZE, GROQ_API_KEY, TOP_K
from ingest import process_file
from llm import stream_rag_answer
from vectordb import add_documents, clear_collection, get_collection, query_documents


def ingest_path(file_path: str) -> None:
    path = Path(file_path).expanduser()
    if not path.is_file():
        print(f"File not found: {path}")
        return
    chunks = process_file(
        path.name,
        path.read_bytes(),
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
    )
    added = add_documents(chunks)
    print(f"Indexed {added} chunk(s) from {path.name}.")


def answer_question(question: str, history: list[dict]) -> str | None:
    contexts = query_documents(question, n_results=TOP_K)
    print("\nAssistant: ", end="", flush=True)
    parts: list[str] = []
    for delta in stream_rag_answer(question=question, contexts=contexts, history=history):
        print(delta, end="", flush=True)
        parts.append(delta)
    print()

    if contexts:
        print("\nSources:")
        for src in contexts:
            snippet = src["text"][:120].replace("\n", " ")
            print(f"  - {src['source']} (chunk {src['chunk_index']}): {snippet}...")
    print()
    return "".join(parts)


def show_database() -> None:
    collection = get_collection()
    total = collection.count()
    print(f"Collection: {collection.name} | Total chunks: {total}")
    if total == 0:
        return
    data = collection.get(include=["documents", "metadatas"])
    for idx, (doc_id, doc, meta) in enumerate(
        zip(data.get("ids", []), data.get("documents", []), data.get("metadatas", [])),
        start=1,
    ):
        source = (meta or {}).get("source", "unknown")
        chunk_index = (meta or {}).get("chunk_index", "?")
        preview = doc[:120].replace("\n", " ")
        print(f"  [{idx}] id={doc_id} | source={source} | chunk={chunk_index}")
        print(f"      {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Terminal CLI for the RAG Chatbot")
    parser.add_argument("--file", "-f", action="append", default=[], help="Document(s) to index on startup")
    parser.add_argument("--ask", "-q", help="Ask a single question and exit")
    parser.add_argument("--show", action="store_true", help="Show all indexed chunks in the database and exit")
    args = parser.parse_args()

    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        print("Warning: GROQ_API_KEY is missing. Set it in .env before asking questions.")

    for f in args.file:
        try:
            ingest_path(f)
        except Exception as exc:
            print(f"Error indexing {f}: {exc}")

    history: list[dict] = []

    if args.show:
        show_database()
        return

    if args.ask:
        try:
            answer_question(args.ask, history)
        except Exception as exc:
            print(f"Error: {exc}")
        return

    print(f"RAG Chatbot CLI (indexed chunks: {get_collection().count()})")
    print("Commands: /add <file_path> | /count | /show | /clear | /exit")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if user_input.lower() == "/count":
            print(f"Indexed chunks: {get_collection().count()}")
            continue
        if user_input.lower() == "/show":
            show_database()
            continue
        if user_input.lower() == "/clear":
            clear_collection()
            print("Database cleared.")
            continue
        if user_input.lower().startswith("/add "):
            try:
                ingest_path(user_input[5:].strip().strip('"'))
            except Exception as exc:
                print(f"Error: {exc}")
            continue

        try:
            answer = answer_question(user_input, history)
            if answer is not None:
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": answer})
        except Exception as exc:
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
