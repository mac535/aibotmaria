import io
from pathlib import Path
from pypdf import PdfReader


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if ext in {".txt", ".md"}:
        return data.decode("utf-8", errors="replace").strip()

    raise ValueError(f"Unsupported file type: {ext}. Use .pdf, .txt, or .md.")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def process_file(
    filename: str,
    data: bytes,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    text = extract_text(filename, data)
    pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    return [
        {
            "id": f"{filename}::chunk_{idx}",
            "text": piece,
            "metadata": {"source": filename, "chunk_index": idx},
        }
        for idx, piece in enumerate(pieces)
    ]
