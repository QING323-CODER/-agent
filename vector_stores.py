from __future__ import annotations

from typing import Any

import chromadb
from langchain_chroma import Chroma

import config_data as cfg


def _get_stored_dim(collection: Any) -> int | None:
    got = collection.get(include=["embeddings"], limit=1)
    embs = got.get("embeddings")
    if embs is None or len(embs) == 0:
        return None
    return len(embs[0])


def _rebuild_collection(
    embedding: Any, texts: list[str], metadatas: list[dict[str, Any]]
) -> Chroma:
    client = chromadb.PersistentClient(path=cfg.persist_directory)
    try:
        client.delete_collection(cfg.collection_name)
    except Exception:
        pass
    vs = Chroma(
        collection_name=cfg.collection_name,
        embedding_function=embedding,
        persist_directory=cfg.persist_directory,
    )
    if texts:
        vs.add_texts(texts, metadatas=metadatas)
    return vs


class VectorStoresService:
    def __init__(self, embedding: Any) -> None:
        self.embedding = embedding
        self.vector_stores = Chroma(
            collection_name=cfg.collection_name,
            embedding_function=self.embedding,
            persist_directory=cfg.persist_directory,
        )
        count = self.vector_stores._collection.count()
        if count:
            stored_dim = _get_stored_dim(self.vector_stores._collection)
            current_dim = len(self.embedding.embed_query("dim_probe"))
            if stored_dim is not None and stored_dim != current_dim:
                got = self.vector_stores._collection.get(include=["documents", "metadatas"])
                texts = got.get("documents") or []
                metadatas = got.get("metadatas") or []
                self.vector_stores = _rebuild_collection(self.embedding, texts, metadatas)

    def get_retriever(self):
        return self.vector_stores.as_retriever(search_kwargs={"k": cfg.search_k})
