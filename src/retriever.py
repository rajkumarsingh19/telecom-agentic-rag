"""Semantic retrieval from the local Chroma vector store."""
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from src.config import load_config

class DocumentRetriever:
    def __init__(self):
        self.config = load_config()
        self.embedding_model = SentenceTransformer(self.config["embedding"]["model"])
        store = Path(self.config["paths"]["vector_store"])
        self.client = chromadb.PersistentClient(path=str(store))
        self.collection = self.client.get_or_create_collection("telecom_knowledge")

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """Return ranked chunks with source filename and distance."""
        if self.collection.count() == 0:
            raise RuntimeError("Vector store is empty. Run ingestion first.")
        vector = self.embedding_model.encode(
            [query], normalize_embeddings=True
        ).tolist()
        count = top_k or self.config["retrieval"]["top_k"]
        result = self.collection.query(
            query_embeddings=vector,
            n_results=min(count, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({
                "text": doc,
                "source": metadata["source"],
                "distance": float(distance),
            })
        return hits
