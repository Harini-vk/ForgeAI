
import json

from pathlib import Path
from uuid import uuid4

from src.llm.base import BaseLLM

from src.rag.vector_store import VectorStore

from src.factory.document_inspector import (
    inspect_document_folder
)

from src.factory.intake_interviewer import (
    run_intake
)

from src.factory.groundability_guard import (
    run_groundability_guard
)

from src.factory.agent_generator import (
    generate_agent
)

from src.runtime.definition_io import (
    save_agent_definition
)

from src.runtime.knowledge_base import (
    prepare_knowledge_base
)

from src.runtime.agent_runner import AgentRunner

from src.evaluation.eval_generator import (
    generate_evaluation_set,
    save_evaluation_set
)

from src.evaluation.eval_runner import (
    run_evaluation
)

from src.evaluation.scorecard import (
    build_scorecard,
    print_scorecard,
    save_scorecard
)

from src.optimizer.optimization_loop import (
    run_optimization_loop
)

from src.reporting.report_generator import (
    generate_report
)


def print_stage(
    number: int,
    title: str
) -> None:

    print("\n" + "=" * 60)

    print(f"STAGE {number}: {title}")

    print("=" * 60)


def save_json(
    data,
    path: Path
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def run_factory(
    llm: BaseLLM,
    brief: str,
    document_dir: str,
    unattended: bool = False,
    max_iterations: int = 3,
    target_pass_rate: float = 1.0
) -> Path:

    if not brief.strip():

        raise ValueError(
            "Agent brief cannot be empty."
        )

    if not 0 <= max_iterations <= 3:

        raise ValueError(
            "Maximum iterations must be between 0 and 3."
        )

    if not 0.0 <= target_pass_rate <= 1.0:

        raise ValueError(
            "Target pass rate must be between 0 and 1."
        )

    document_path = Path(
        document_dir
    ).resolve()

    if not document_path.is_dir():

        raise ValueError(
            f"Invalid document directory: {document_path}"
        )

    # ==========================================
    # STAGE 1: DOCUMENT INSPECTION
    # ==========================================

    print_stage(
        1,
        "DOCUMENT INSPECTION"
    )

    document_report = inspect_document_folder(
        str(document_path)
    )

    if document_report["readable_files"] == 0:

        raise ValueError(
            "No readable documents found."
        )

    print(
        "Readable files:",
        document_report["readable_files"]
    )

    print(
        "Total words:",
        document_report["total_words"]
    )

    # ==========================================
    # STAGE 2: REQUIREMENTS GATHERING
    # ==========================================

    print_stage(
        2,
        "REQUIREMENTS GATHERING"
    )

    requirements = run_intake(
        llm=llm,

        brief=brief,

        document_dir=str(document_path),

        unattended=unattended
    )

    print(
        requirements.model_dump_json(
            indent=4
        )
    )

    # ==========================================
    # STAGE 3: GROUNDABILITY ASSESSMENT
    # ==========================================

    print_stage(
        3,
        "GROUNDABILITY ASSESSMENT"
    )

    inspection_store = VectorStore(
        collection_name=(
            f"inspection_{uuid4().hex[:12]}"
        ),

        db_path="artifacts/chroma_db",

        chunk_size=80,

        overlap=15
    )

    index_report = (
        inspection_store.index_documents(
            str(document_path)
        )
    )

    if index_report["total_chunks"] == 0:

        raise ValueError(
            "No document chunks could be indexed."
        )

    if index_report["errors"]:

        print(
            "Indexing warnings:",
            index_report["errors"]
        )

    groundability = run_groundability_guard(
        llm=llm,

        requirements=requirements,

        vector_store=inspection_store
    )

    print(
        "Groundability coverage:",
        f"{groundability.coverage_score:.1%}"
    )

    if not groundability.ready_for_generation:

        raise ValueError(
            "Agent generation blocked: "
            "no supported topics identified."
        )

    # ==========================================
    # STAGE 4: AGENT GENERATION
    # ==========================================

    print_stage(
        4,
        "AGENT GENERATION"
    )

    definition = generate_agent(
        llm=llm,

        requirements=requirements,

        groundability=groundability,

        document_report=document_report
    )

    output_dir = (
        Path("artifacts/agents")
        / definition.agent_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_json(
        document_report,
        output_dir / "document_report.json"
    )

    save_json(
        requirements.model_dump(mode="json"),
        output_dir / "requirements.json"
    )

    save_json(
        groundability.model_dump(mode="json"),
        output_dir / "groundability.json"
    )

    save_agent_definition(
        definition,
        output_dir / "agent.json"
    )

    print(
        "Generated agent:",
        definition.name
    )

    print(
        "Artifact directory:",
        output_dir
    )

    # ==========================================
    # STAGE 5: EVALUATION GENERATION
    # ==========================================

    print_stage(
        5,
        "EVALUATION GENERATION"
    )

    evaluation_set = generate_evaluation_set(
        llm=llm,

        definition=definition,

        requirements=requirements,

        groundability=groundability
    )

    save_evaluation_set(
        evaluation_set,
        output_dir / "eval_set.json"
    )

    # ==========================================
    # STAGE 6: BASELINE EVALUATION
    # ==========================================

    print_stage(
        6,
        "BASELINE EVALUATION"
    )

    vector_store = prepare_knowledge_base(
        agent=definition,
        rebuild=False
    )

    runner = AgentRunner(
        definition=definition,

        llm=llm,

        vector_store=vector_store
    )

    results = run_evaluation(
        llm=llm,

        runner=runner,

        definition=definition,

        evaluation_set=evaluation_set,

        checkpoint_path=(
            output_dir
            / "evaluation_results_0.json"
        )
    )

    baseline = build_scorecard(
        agent_id=definition.agent_id,

        results=results,

        iteration=0
    )

    save_scorecard(
        baseline,
        output_dir / "scorecard_0.json"
    )

    print_scorecard(baseline)

    # ==========================================
    # STAGE 7: CRITIC AND OPTIMIZATION
    # ==========================================

    print_stage(
        7,
        "CRITIC AND OPTIMIZATION"
    )

    final_definition, final_scorecard, logs = (
        run_optimization_loop(
            llm=llm,

            definition=definition,

            evaluation_set=evaluation_set,

            baseline_scorecard=baseline,

            output_dir=output_dir,

            max_iterations=max_iterations,

            target_pass_rate=target_pass_rate
        )
    )

    # ==========================================
    # STAGE 8: FINAL REPORT
    # ==========================================

    print_stage(
        8,
        "FINAL REPORT GENERATION"
    )

    report_path = generate_report(
        definition=final_definition,

        requirements=requirements,

        groundability=groundability,

        evaluation_set=evaluation_set,

        baseline=baseline,

        final=final_scorecard,

        logs=logs,

        output_dir=output_dir
    )

    print("\n" + "=" * 60)

    print("FORGEAI PIPELINE COMPLETED")

    print("=" * 60)

    print(
        "Agent:",
        final_definition.name
    )

    print(
        "Baseline:",
        f"{baseline.pass_rate:.1%}"
    )

    print(
        "Final score:",
        f"{final_scorecard.pass_rate:.1%}"
    )

    print(
        "Artifacts:",
        output_dir
    )

    print(
        "Report:",
        report_path
    )

    print("\nStart chatting with your agent:")

    print(
        f'python chat.py --agent '
        f'"{output_dir / "agent_final.json"}"'
    )

    return output_dir
