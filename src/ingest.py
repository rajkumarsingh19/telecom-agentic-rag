"""Load Markdown files, split them into chunks, and persist Chroma vectors."""
from pathlib import Path
import argparse
import chromadb
from sentence_transformers import SentenceTransformer
from src.config import load_config

def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text by character windows while retaining a small overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

def ingest() -> int:
    config = load_config()
    raw_dir = Path(config["paths"]["raw_docs"])
    store_dir = Path(config["paths"]["vector_store"])
    markdown_files = sorted(raw_dir.glob("*.md"))
    if not markdown_files:
        raise FileNotFoundError(f"No .md files found in {raw_dir}")

    model = SentenceTransformer(config["embedding"]["model"])
    client = chromadb.PersistentClient(path=str(store_dir))
    collection = client.get_or_create_collection("telecom_knowledge")

    # Rebuild this small learning collection deterministically on each ingestion.
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    all_ids, all_docs, all_meta, all_embeddings = [], [], [], []
    size = config["chunking"]["chunk_size"]
    overlap = config["chunking"]["chunk_overlap"]

    for path in markdown_files:
        content = path.read_text(encoding="utf-8")
        for index, chunk in enumerate(split_text(content, size, overlap)):
            all_ids.append(f"{path.stem}-{index}")
            all_docs.append(chunk)
            all_meta.append({"source": path.name, "chunk": index})

    all_embeddings = model.encode(all_docs, normalize_embeddings=True).tolist()
    collection.add(
        ids=all_ids,
        documents=all_docs,
        metadatas=all_meta,
        embeddings=all_embeddings,
    )
    print(f"Ingested {len(all_docs)} chunks from {len(markdown_files)} Markdown files.")
    print(f"Vector store: {store_dir}")
    return len(all_docs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Markdown knowledge documents.")
    parser.parse_args()
    ingest()
