
import re
from typing import Any


CITATION_PATTERN = re.compile(
    r"\[([DT]\d+)\]|【([DT]\d+)】"
)


def build_document_evidence(
    retrieved_chunks: list[dict[str, Any]]
) -> dict[str, dict]:

    evidence = {}
    seen_ids = set()

    for chunk in retrieved_chunks:

        chunk_id = chunk.get("id")
        source = chunk.get("source")

        if not chunk_id or not source:
            raise ValueError(
                "Retrieved chunk is missing ID or source."
            )

        if chunk_id in seen_ids:
            continue

        reference = f"D{len(evidence) + 1}"

        evidence[reference] = {
            "reference": reference,
            "type": "document",
            "chunk_id": chunk_id,
            "source": source,
            "source_path": chunk.get("source_path"),
            "chunk_index": chunk.get("chunk_index"),
            "page": chunk.get("page"),
            "row": chunk.get("row"),
            "distance": chunk.get("distance"),
            "text": chunk["text"]
        }

        seen_ids.add(chunk_id)

    return evidence


def build_tool_evidence(
    tool_history: list[dict[str, Any]]
) -> dict[str, dict]:

    evidence = {}

    for entry in tool_history:

        result = entry.get("result", {})

        # Failed executions are not factual evidence.
        if result.get("ok") is not True:
            continue

        reference = entry.get("reference")

        if not reference:
            raise ValueError(
                "Tool execution is missing its reference."
            )

        if reference in evidence:
            raise ValueError(
                f"Duplicate tool reference: {reference}"
            )

        evidence[reference] = {
            "reference": reference,
            "type": "tool",
            "tool": entry["name"],
            "tool_call_id": entry["tool_call_id"],
            "arguments": entry["arguments"],
            "result": result["result"]
        }

    return evidence


def validate_citations(
    answer: str,
    evidence: dict[str, dict],
    require_citations: bool = True
) -> list[dict]:

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer cannot be empty.")

    references = [
    match.group(1) or match.group(2)
    for match in CITATION_PATTERN.finditer(answer)
]

    # Remove duplicates while preserving order.
    references = list(dict.fromkeys(references))

    if require_citations and not references:
        raise ValueError(
            "Answer does not contain required citations."
        )

    citations = []

    for reference in references:

        if reference not in evidence:
            raise ValueError(
                f"Unknown citation reference: {reference}"
            )

        citations.append(evidence[reference])

    return citations
