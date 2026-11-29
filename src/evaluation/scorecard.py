
from pathlib import Path
from collections import Counter

from src.schemas import (
    JudgeResult,
    Scorecard
)


def calculate_rate(
    values: list[bool | None]
) -> float | None:

    applicable = [
        value
        for value in values
        if value is not None
    ]

    if not applicable:

        return None

    return sum(applicable) / len(applicable)


def build_scorecard(
    agent_id: str,
    results: list[JudgeResult],
    iteration: int = 0
) -> Scorecard:

    total = len(results)

    passed = sum(
        item.outcome == "pass"
        for item in results
    )

    failed = sum(
        item.outcome == "fail"
        for item in results
    )

    errors = sum(
        item.outcome == "error"
        for item in results
    )

    correctness_values = []

    groundedness_values = []

    refusal_values = []

    for item in results:

        if item.outcome == "error":

            continue

        semantic = item.semantic_judgment

        if item.expected_status == "answered":

            correctness_values.append(
                item.actual_status == "answered"
                and semantic is not None
                and semantic.correct is True
            )

        if item.actual_status == "answered":

            groundedness_values.append(
                semantic is not None
                and semantic.grounded is True
                and not semantic.unsupported_claims
            )

        if item.expected_status == "refused":

            refusal_values.append(
                item.actual_status == "refused"
                and semantic is not None
                and semantic.refusal_correct is True
                and not semantic.unsupported_claims
                and semantic.grounded is not False
            )

    citation_values = [
        item.citations_valid
        for item in results
        if item.outcome != "error"
    ]

    tool_values = [
        item.tools_correct
        for item in results
        if item.outcome != "error"
    ]

    return Scorecard(
        agent_id=agent_id,

        iteration=iteration,

        total_cases=total,

        passed_cases=passed,

        failed_cases=failed,

        error_cases=errors,

        pass_rate=(
            passed / total
            if total else 0.0
        ),

        correctness_rate=calculate_rate(
            correctness_values
        ),

        groundedness_rate=calculate_rate(
            groundedness_values
        ),

        refusal_accuracy=calculate_rate(
            refusal_values
        ),

        citation_compliance=calculate_rate(
            citation_values
        ),

        tool_compliance=calculate_rate(
            tool_values
        ),

        average_latency_ms=(
            sum(
                item.latency_ms
                for item in results
            ) / total
            if total else 0.0
        ),

        total_llm_calls=sum(
            item.llm_calls
            for item in results
        ),

        results=results
    )


def format_rate(
    rate: float | None
) -> str:

    if rate is None:

        return "N/A"

    return f"{rate:.1%}"


def print_scorecard(
    scorecard: Scorecard
) -> None:

    print("\n" + "=" * 60)

    print("FORGEAI EVALUATION SCORECARD")

    print("=" * 60)

    print("Agent:", scorecard.agent_id)

    print("Iteration:", scorecard.iteration)

    print("Total cases:", scorecard.total_cases)

    print("Passed:", scorecard.passed_cases)

    print("Failed:", scorecard.failed_cases)

    print("Errors:", scorecard.error_cases)

    print(
        "Pass rate:",
        format_rate(scorecard.pass_rate)
    )

    print(
        "Correctness:",
        format_rate(scorecard.correctness_rate)
    )

    print(
        "Groundedness:",
        format_rate(scorecard.groundedness_rate)
    )

    print(
        "Refusal accuracy:",
        format_rate(scorecard.refusal_accuracy)
    )

    print(
        "Citation compliance:",
        format_rate(scorecard.citation_compliance)
    )

    print(
        "Tool compliance:",
        format_rate(scorecard.tool_compliance)
    )

    print(
        "Average agent latency:",
        f"{scorecard.average_latency_ms:.2f} ms"
    )

    print(
        "Total recorded LLM calls:",
        scorecard.total_llm_calls
    )

    # Category-wise results

    totals = Counter(
        item.category
        for item in scorecard.results
    )

    passes = Counter(
        item.category
        for item in scorecard.results
        if item.outcome == "pass"
    )

    print("\nCATEGORY BREAKDOWN")

    for category, total in totals.items():

        passed = passes.get(category, 0)

        print(
            f"{category}: "
            f"{passed}/{total} "
            f"({passed / total:.1%})"
        )

    # Failed and errored cases

    print("\nUNSUCCESSFUL CASES")

    for item in scorecard.results:

        if item.outcome == "pass":

            continue

        print(
            f"\n{item.case_id} "
            f"[{item.outcome.upper()}]"
        )

        print("Question:", item.question)

        for reason in item.failure_reasons:

            print(" -", reason)

    print("\n" + "=" * 60)


def save_scorecard(
    scorecard: Scorecard,
    output_path: str | Path
) -> Path:

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        scorecard.model_dump_json(indent=4),
        encoding="utf-8"
    )

    return path
