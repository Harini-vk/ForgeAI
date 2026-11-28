
from pathlib import Path
from typing import Any
import re
from src.rag.chunking import chunk_text
from src.rag.document_loader import SUPPORTED_EXTENSIONS
import pymupdf
import csv


SUPPORTED_EXTENSIONS = {".txt", ".md",".pdf",".csv",".docx"}


def load_sections(
    file_path: str | Path
) -> list[dict[str, Any]]:

    if not isinstance(file_path, (str, Path)):
        raise TypeError("file_path must be a string or Path.")

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    # TXT and Markdown
    if extension in {".txt", ".md"}:
        return [
            {
                "text": path.read_text(encoding="utf-8-sig")
            }
        ]

    # PDF
    if extension == ".pdf":
        sections = []

        with pymupdf.open(path) as document:
            for index, page in enumerate(document):
                sections.append({
                    "text": page.get_text(sort=True),
                    "page": index + 1
                })

        return sections

    # CSV
    if extension == ".csv":
        sections = []

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for index, row in enumerate(reader, start=1):

                text = " | ".join(
                    f"{key}: {value}"
                    for key, value in row.items()
                    if key is not None and value is not None
                )

                sections.append({
                    "text": text,
                    "row": index
                })

        return sections

    raise ValueError(f"Unsupported file type: {extension}")


def load_document(file_path: str | Path) -> str:
    """Return the complete extracted document text."""

    sections = load_sections(file_path)

    return "\n".join(
        section["text"] for section in sections
    )

def clean_text(text: str) -> str:
    """Normalize whitespace while preserving word boundaries."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    # Normalize Windows and Unix line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary whitespace around line breaks.
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)

    # Collapse repeated spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def process_document(
    file_path: str | Path,
    chunk_size: int = 80,
    overlap: int = 15,
) -> list[dict[str, Any]]:

    path = Path(file_path)
    sections = load_sections(path)

    results = []

    for section in sections:

        text = clean_text(section["text"])

        if not text:
            continue

        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk in chunks:

            metadata = {
                "text": chunk,
                "source": path.name,
                "chunk_index": len(results),
                "word_count": len(chunk.split())
            }

            if "page" in section:
                metadata["page"] = section["page"]

            if "row" in section:
                metadata["row"] = section["row"]

            results.append(metadata)

    return results
