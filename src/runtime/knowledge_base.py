
from src.schemas import AgentDefinition

from src.rag.vector_store import VectorStore


def prepare_knowledge_base(
    agent: AgentDefinition,
    db_path: str = "artifacts/chroma_db",
    rebuild: bool = False
) -> VectorStore:

    store = VectorStore(
        collection_name=agent.knowledge_base.collection_name,
        db_path=db_path,
        chunk_size=agent.retrieval.chunk_size,
        overlap=agent.retrieval.overlap
    )

    if rebuild or store.count() == 0:

        if rebuild:
            store.clear()

        report = store.index_documents(
            agent.knowledge_base.document_dir
        )

        if report["errors"]:

            raise RuntimeError(
                f"Knowledge base indexing failed: "
                f"{report['errors']}"
            )

        if report["total_chunks"] == 0:

            raise ValueError(
                "No indexable document content found."
            )

    return store
