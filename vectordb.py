from functools import lru_cache
import chromadb
from chromadb.config import Settings
from chromadb.errors import InvalidArgumentError
from model2vec import StaticModel

from config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K


@lru_cache(maxsize=1)
def get_embedder(model_name: str = EMBEDDING_MODEL) -> StaticModel:
    return StaticModel.from_pretrained(model_name)


@lru_cache(maxsize=4)
def get_client(path: str = CHROMA_PATH) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(path: str = CHROMA_PATH, name: str = COLLECTION_NAME):
    client = get_client(path)
    return client.get_or_create_collection(name=name)


def add_documents(chunks: list[dict], collection=None, batch_size: int = 256) -> int:
    if not chunks:
        return 0
    target = collection if collection is not None else get_collection()
    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts).tolist()

    try:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            target.upsert(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["metadata"] for c in batch],
                embeddings=embeddings[i : i + batch_size],
            )
    except InvalidArgumentError as exc:
        raise ValueError(
            "Embedding dimension mismatch with existing DB. Click 'Clear DB' and re-index."
        ) from exc
    return len(chunks)


def query_documents(query: str, n_results: int = TOP_K, collection=None) -> list[dict]:
    target = collection if collection is not None else get_collection()
    total = target.count()
    if total == 0:
        return []

    limit = min(n_results, total)
    normalized = query.strip().lower()
    overview_phrases = {
        "explain",
        "explain this",
        "explain document",
        "explain the document",
        "summarize",
        "summary",
        "what is this",
        "what is in this document",
        "overview",
    }

    if normalized in overview_phrases or (
        len(normalized.split()) <= 4
        and any(word in normalized for word in ("explain", "summarize", "summary", "overview"))
    ):
        raw = target.get(limit=limit, include=["documents", "metadatas"])
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])
        distances = [None] * len(docs)
    else:
        query_embedding = get_embedder().encode([query])[0].tolist()
        try:
            results = target.query(
                query_embeddings=[query_embedding],
                n_results=limit,
            )
        except InvalidArgumentError as exc:
            raise ValueError(
                "Embedding dimension mismatch with existing DB. Click 'Clear DB' and re-index."
            ) from exc
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

    hits: list[dict] = []
    for doc, meta, dist in zip(docs, metas, distances):
        hits.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "distance": dist,
            }
        )
    return hits


def clear_collection(path: str = CHROMA_PATH, name: str = COLLECTION_NAME) -> None:
    client = get_client(path)
    try:
        client.delete_collection(name=name)
    except Exception:
        pass
    client.get_or_create_collection(name=name)
