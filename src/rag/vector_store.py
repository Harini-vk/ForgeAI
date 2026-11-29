
import hashlib
import logging
from pathlib import Path
from typing import Any

import chromadb

from src.rag.embeddings import embed_texts, embed_query
from src.rag.document_loader import find_documents
from src.rag.ingestion import process_document


logger = logging.getLogger(__name__)


class VectorStore:

    def __init__(
        self,
        collection_name: str,
        db_path: str = "artifacts/chroma_db",
        chunk_size: int = 80,
        overlap: int = 15
    ):

        self.chunk_size = chunk_size
        self.overlap = overlap

        self.client = chromadb.PersistentClient(
            path=db_path
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None
        )

    @staticmethod
    def _document_key(file_path: Path) -> str:

        identity = str(file_path.resolve())

        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:16]

    @staticmethod
    def _chunk_id(
        document_key: str,
        chunk_index: int
    ) -> str:

        return f"{document_key}_{chunk_index}"

    def _get_existing_chunk_ids(
        self,
        document_key: str
    ) -> list[str]:

        result = self.collection.get(
            where={"document_id": document_key},
            include=[]
        )

        return result["ids"]

    def index_document(
        self,
        file_path: str | Path
    ) -> int:

        path = Path(file_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        documents = process_document(
            path,
            chunk_size=self.chunk_size,
            overlap=self.overlap
        )

        document_key = self._document_key(path)

        if not documents:

            existing_ids = self._get_existing_chunk_ids(
                document_key
            )

            if existing_ids:
                self.collection.delete(ids=existing_ids)

            return 0

        texts = [doc["text"] for doc in documents]

        vectors = embed_texts(texts)

        ids = [
            self._chunk_id(
                document_key,
                doc["chunk_index"]
            )
            for doc in documents
        ]

        metadatas = []

        for doc in documents:

            metadata = {
                "source": path.name,
                "source_path": str(path),
                "document_id": document_key,
                "chunk_index": doc["chunk_index"],
                "word_count": doc["word_count"]
            }

            if "page" in doc:
                metadata["page"] = doc["page"]

            if "row" in doc:
                metadata["row"] = doc["row"]

            metadatas.append(metadata)

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas
        )

        existing_ids = self._get_existing_chunk_ids(
            document_key
        )

        stale_ids = sorted(
            set(existing_ids) - set(ids)
        )

        if stale_ids:
            self.collection.delete(ids=stale_ids)

        return len(documents)

    def index_documents(
        self,
        data_dir: str | Path
    ) -> dict[str, Any]:

        directory = Path(data_dir).resolve()

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Directory not found: {directory}"
            )

        files = find_documents(directory)

        indexed = {}
        errors = {}

        for file_path in files:

            path = Path(file_path)

            try:
                count = self.index_document(path)
                indexed[str(path)] = count

            except Exception as exc:
                errors[str(path)] = str(exc)

                logger.exception(
                    "Failed to index %s", path.name
                )

        return {
            "indexed_documents": indexed,
            "errors": errors,
            "total_chunks": self.collection.count()
        }

    def count(self) -> int:

        return self.collection.count()

    
    
    
    def search_documents(
        self,
        query: str,
        top_k: int = 3
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        count = self.collection.count()

        if count == 0:
            return []

        query_vector = embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = []

        ids = results["ids"][0]
        texts = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, text, metadata, distance in zip(
            ids, texts, metadatas, distances
        ):

            retrieved.append({
                "id": chunk_id,
                "text": text,
                "source": metadata.get("source", "unknown"),
                "source_path": metadata.get("source_path"),
                "document_id": metadata.get("document_id"),
                "chunk_index": metadata.get("chunk_index"),
                "word_count": metadata.get("word_count"),
                "page": metadata.get("page"),
                "row": metadata.get("row"),
                "distance": float(distance)
            })

        return retrieved


    def clear(self) -> None:

        result = self.collection.get(
            include=[]
        )

        ids = result["ids"]

        if ids:
            self.collection.delete(ids=ids)