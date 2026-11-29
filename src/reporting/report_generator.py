
import json

from pathlib import Path
from collections import Counter
from datetime import datetime

from src.schemas import (
    AgentDefinition,
    AgentRequirements,
    GroundabilityReport,
    EvalSet,
    Scorecard,
    IterationLog
)


def format_rate(rate: float | None) -> str:

    return "N/A" if rate is None else f"{rate:.1%}"


def generate_report(
    definition: AgentDefinition,
    requirements: AgentRequirements,
    groundability: GroundabilityReport,
    evaluation_set: EvalSet,
    baseline: Scorecard,
    final: Scorecard,
    logs: list[IterationLog],
    output_dir: str | Path
) -> Path:

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    improvement = (
        final.pass_rate - baseline.pass_rate
    ) * 100

    lines = [
        f"# ForgeAI Report: {definition.name}",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 1. Agent Overview",
        "",
        f"- Agent ID: {definition.agent_id}",
        f"- Purpose: {definition.purpose}",
        f"- Audience: {requirements.audience}",
        f"- Scope: {requirements.scope}",
        f"- Tone: {requirements.tone}",
        f"- Documents: {requirements.document_dir}",
        f"- Tools: {', '.join(definition.tools) or 'None'}",
        "",
        "## 2. Groundability Assessment",
        "",
        f"Document coverage: {groundability.coverage_score:.1%}",
        "",
        "| Topic | Status | Reason |",
        "|---|---|---|"
    ]

    for item in groundability.assessments:

        reason = item.reason.replace(
            "|", "/"
        ).replace("\n", " ")

        topic = item.topic.replace("|", "/")

        lines.append(
            f"| {topic} | {item.status} | {reason} |"
        )

    lines.extend([
        "",
        "## 3. Final Agent Configuration",
        "",
        f"- Chunk size: {definition.retrieval.chunk_size}",
        f"- Chunk overlap: {definition.retrieval.overlap}",
        f"- Retrieval top_k: {definition.retrieval.top_k}",
        f"- Temperature: {definition.generation.temperature}",
        f"- Citations required: {definition.output_contract.require_citations}",
        f"- Unsupported questions refused: {definition.output_contract.refuse_unsupported}",
        "",
        "## 4. Evaluation Dataset",
        "",
        f"Total generated cases: {len(evaluation_set.cases)}",
        ""
    ])

    categories = Counter(
        case.category
        for case in evaluation_set.cases
    )

    for category, count in categories.items():

        lines.append(
            f"- {category}: {count}"
        )

    lines.extend([
        "",
        "### Dataset generation notes",
        ""
    ])

    for note in evaluation_set.generation_notes:

        lines.append(f"- {note}")

    lines.extend([
        "",
        "## 5. Baseline vs Final Performance",
        "",
        "| Metric | Baseline | Final |",
        "|---|---:|---:|",
        f"| Total cases | {baseline.total_cases} | {final.total_cases} |",
        f"| Passed | {baseline.passed_cases} | {final.passed_cases} |",
        f"| Failed | {baseline.failed_cases} | {final.failed_cases} |",
        f"| Execution errors | {baseline.error_cases} | {final.error_cases} |",
        f"| Pass rate | {format_rate(baseline.pass_rate)} | {format_rate(final.pass_rate)} |",
        f"| Correctness | {format_rate(baseline.correctness_rate)} | {format_rate(final.correctness_rate)} |",
        f"| Groundedness | {format_rate(baseline.groundedness_rate)} | {format_rate(final.groundedness_rate)} |",
        f"| Refusal accuracy | {format_rate(baseline.refusal_accuracy)} | {format_rate(final.refusal_accuracy)} |",
        f"| Citation compliance | {format_rate(baseline.citation_compliance)} | {format_rate(final.citation_compliance)} |",
        f"| Tool compliance | {format_rate(baseline.tool_compliance)} | {format_rate(final.tool_compliance)} |",
        f"| Average latency (ms) | {baseline.average_latency_ms:.2f} | {final.average_latency_ms:.2f} |",
        f"| Recorded LLM calls | {baseline.total_llm_calls} | {final.total_llm_calls} |",
        "",
        f"Pass-rate improvement: {improvement:+.2f} percentage points.",
        "",
        "Execution errors count against overall pass rate "
        "but are excluded from semantic quality metrics.",
        "",
        "## 6. Optimization History",
        ""
    ])

    if not logs:

        lines.append(
            "No candidate optimization iterations "
            "were completed."
        )

    for log in logs:

        lines.extend([
            f"### Iteration {log.iteration}",
            "",
            f"- Accepted: {log.accepted}",
            f"- Score before: {log.score_before:.1%}",
            f"- Score after: {log.score_after:.1%}",
            f"- Decision: {log.reason}",
            f"- Patch reasoning: {log.patch.reason}",
            f"- New top_k: {log.patch.top_k}",
            "",
            "Prompt addition:",
            "",
            log.patch.prompt_addition or "None",
            "",
            "Diagnosed failures:",
            ""
        ])

        for failure in log.failures:

            lines.append(
                f"- {failure.case_id}: "
                f"{failure.failure_type} — "
                f"{failure.reason}"
            )

    summary_path = (
        output_dir / "optimization_summary.json"
    )

    if summary_path.exists():

        summary = json.loads(
            summary_path.read_text(
                encoding="utf-8"
            )
        )

        lines.extend([
            "",
            "### Optimization stopping reason",
            "",
            summary.get(
                "stop_reason",
                "Not recorded."
            )
        ])

    lines.extend([
        "",
        "## 7. Remaining Unsuccessful Cases",
        ""
    ])

    unsuccessful = [
        result
        for result in final.results
        if result.outcome != "pass"
    ]

    if not unsuccessful:

        lines.append(
            "All generated evaluation cases passed."
        )

    for result in unsuccessful:

        lines.extend([
            f"### {result.case_id}",
            "",
            f"- Question: {result.question}",
            f"- Expected: {result.expected_status}",
            f"- Actual: {result.actual_status}",
            f"- Outcome: {result.outcome}",
            f"- Answer: {result.actual_answer}",
            ""
        ])

        for reason in result.failure_reasons:

            lines.append(f"- {reason}")

        lines.append("")

    lines.extend([
        "",
        "## 8. Unsupported or Unverified Topics",
        ""
    ])

    if not groundability.unverified_topics:

        lines.append(
            "No unverified required topics identified."
        )

    for topic in groundability.unverified_topics:

        lines.append(f"- {topic}")

    lines.extend([
        "",
        "## 9. Limitations",
        "",
        "- Generated evaluation cases may contain "
        "semantic defects despite deterministic validation.",
        "- LLM judging may introduce bias.",
        "- API rate limits can affect measured performance.",
        "- Retrieval failure does not prove information "
        "is absent from the original documents.",
        "- Optimization uses the same evaluation dataset; "
        "improvement does not establish unseen-question performance.",
        "- Document coverage is an estimate based on "
        "retrieved evidence.",
        "",
        "## 10. Running the Final Agent",
        "",
        "```powershell",
        f'python chat.py --agent "{output_dir / "agent_final.json"}"',
        "```",
        ""
    ])

    report_path = output_dir / "report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return report_path
