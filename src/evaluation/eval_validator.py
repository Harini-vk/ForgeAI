
from collections import Counter
from difflib import SequenceMatcher

from src.schemas import (
    EvalCase,
    EvalSet,
    AgentDefinition
)


def normalize_text(text: str) -> str:

    return " ".join(
        text.casefold().split()
    )


def verify_evidence(
    expected_evidence,
    source_evidence: list[dict]
) -> bool:

    quote = normalize_text(
        expected_evidence.quote
    )

    if not quote:
        return False

    for section in source_evidence:

        if section["source"] != expected_evidence.source:
            continue

        if expected_evidence.page is not None:

            if section.get("page") != expected_evidence.page:
                continue

        if expected_evidence.row is not None:

            if section.get("row") != expected_evidence.row:
                continue

        if quote in normalize_text(section["text"]):
            return True

    return False


def is_duplicate_question(
    question: str,
    existing_questions: list[str],
    threshold: float = 0.92
) -> bool:

    normalized = normalize_text(
        question
    ).rstrip("?.!")

    for existing in existing_questions:

        existing = normalize_text(
            existing
        ).rstrip("?.!")

        similarity = SequenceMatcher(
            None,
            normalized,
            existing
        ).ratio()

        if similarity >= threshold:
            return True

    return False


def validate_eval_case(
    case: EvalCase,
    source_evidence: list[dict],
    definition: AgentDefinition,
    existing_questions: list[str]
) -> list[str]:

    errors = []

    # Question validation

    if not case.question.strip():

        errors.append("Empty question.")

    if is_duplicate_question(
        case.question,
        existing_questions
    ):

        errors.append(
            "Duplicate or highly similar question."
        )

    # Expected behaviour validation

    answer_categories = {
        "answerable",
        "multi_document",
        "tool_dependent"
    }

    refusal_categories = {
        "out_of_scope",
        "missing_evidence"
    }

    if (
        case.category in answer_categories
        and case.expected_status != "answered"
    ):

        errors.append(
            "Category requires an answered status."
        )

    if (
        case.category in refusal_categories
        and case.expected_status != "refused"
    ):

        errors.append(
            "Category requires a refused status."
        )

    # Answerable cases

    if case.expected_status == "answered":

        if not case.expected_facts:

            errors.append(
                "Answerable case has no expected facts."
            )

        elif any(
            not fact.strip()
            for fact in case.expected_facts
        ):

            errors.append("Empty expected fact.")

        if (
            not case.expected_evidence
            and case.category != "tool_dependent"
        ):

            errors.append(
                "Answerable case has no source evidence."
            )

    # Refusal cases

    if case.expected_status == "refused":

        if case.expected_facts:

            errors.append(
                "Refusal case contains expected facts."
            )

        if case.required_tools:

            errors.append(
                "Refusal case requires tool execution."
            )

    # Verify every supplied quotation

    for evidence in case.expected_evidence:

        if not verify_evidence(
            evidence,
            source_evidence
        ):

            errors.append(
                f"Invalid evidence from {evidence.source}: "
                f"{evidence.quote}"
            )

    # Multi-document validation

    if case.category == "multi_document":

        sources = {
            item.source
            for item in case.expected_evidence
        }

        if len(sources) < 2:

            errors.append(
                "Multi-document case requires "
                "at least two distinct sources."
            )

    # Tool validation

    if not set(case.required_tools).issubset(
        definition.tools
    ):

        errors.append(
            "Case requires unavailable tools."
        )

    if (
        case.category == "tool_dependent"
        and not case.required_tools
    ):

        errors.append(
            "Tool-dependent case requires no tools."
        )

    if (
        "csv_lookup" in case.required_tools
        and not case.expected_evidence
    ):

        errors.append(
            "CSV lookup case has no source evidence."
        )

    return errors


def validate_evaluation_set(
    evaluation_set: EvalSet,
    definition: AgentDefinition,
    source_evidence: list[dict],
    plan: dict[str, int]
) -> list[str]:

    errors = []

    if evaluation_set.agent_id != definition.agent_id:

        errors.append("Agent ID mismatch.")

    if len(evaluation_set.cases) < 20:

        errors.append(
            "At least 20 evaluation cases required."
        )

    seen_ids = set()

    seen_questions = []

    for case in evaluation_set.cases:

        if case.case_id in seen_ids:

            errors.append(
                f"Duplicate case ID: {case.case_id}"
            )

        seen_ids.add(case.case_id)

        case_errors = validate_eval_case(
            case=case,
            source_evidence=source_evidence,
            definition=definition,
            existing_questions=seen_questions
        )

        for error in case_errors:

            errors.append(
                f"{case.case_id}: {error}"
            )

        seen_questions.append(case.question)

    counts = Counter(
        case.category
        for case in evaluation_set.cases
    )

    for category, expected_count in plan.items():

        actual_count = counts.get(category, 0)

        if actual_count < expected_count:

            errors.append(
                f"{category}: expected "
                f"{expected_count}, got {actual_count}."
            )

    return errors
