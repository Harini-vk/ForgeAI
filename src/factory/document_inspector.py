from pathlib import Path
from typing import Any

from src.rag.document_loader import find_documents

from src.rag.ingestion import (
    load_sections,
    clean_text
)

def inspect_document(
    file_path: str | Path,
    preview_words: int = 300
) -> dict[str, Any]:

    path = Path(file_path)

    if preview_words < 1:
        raise ValueError(
            "preview_words must be positive."
        )

    sections = load_sections(path)

    cleaned_sections = []

    for section in sections:

        text = clean_text(section["text"])

        if text:
            cleaned_sections.append(text)

    full_text = "\n".join(cleaned_sections)

    words = full_text.split()

    preview = " ".join(
        words[:preview_words]
    )

    return {
        "filename": path.name,
        "file_path": str(path.resolve()),
        "file_type": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "section_count": len(sections),
        "word_count": len(words),
        "is_empty": not bool(words),
        "preview": preview,
        "preview_truncated": len(words) > preview_words
    }



def inspect_document_folder(
    document_dir: str | Path,
    preview_words: int = 300
) -> dict[str, Any]:

    directory = Path(document_dir).resolve()

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Directory not found: {directory}"
        )

    files = find_documents(directory)

    documents = []
    errors = []

    for file_path in files:

        try:

            report = inspect_document(
                file_path,
                preview_words=preview_words
            )

            documents.append(report)

        except Exception as exc:

            errors.append({
                "file_path": str(file_path),
                "error_type": type(exc).__name__,
                "error": str(exc)
            })

    readable_documents = [
        doc for doc in documents
        if not doc["is_empty"]
    ]

    return {
        "document_dir": str(directory),
        "total_files": len(files),
        "processed_files": len(documents),
        "readable_files": len(readable_documents),
        "empty_files": (
            len(documents) - len(readable_documents)
        ),
        "failed_files": len(errors),
        "total_words": sum(
            doc["word_count"]
            for doc in documents
        ),
        "documents": documents,
        "errors": errors
    }
