
import json
import time
from pathlib import Path

from src.llm.base import BaseLLM

from src.runtime.agent_runner import AgentRunner

from src.evaluation.judge import evaluate_case

from src.schemas import (
    AgentDefinition,
    EvalSet,
    JudgeResult
)


def save_partial_results(
    results: list[JudgeResult],
    output_path: str | Path
) -> None:

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data = [
        result.model_dump(mode="json")
        for result in results
    ]

    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def run_evaluation(
    llm: BaseLLM,
    runner: AgentRunner,
    definition: AgentDefinition,
    evaluation_set: EvalSet,
    checkpoint_path: str | Path | None = None
) -> list[JudgeResult]:

    if evaluation_set.agent_id != definition.agent_id:

        raise ValueError(
            "Evaluation set belongs to "
            "a different agent."
        )

    results = []

    total = len(evaluation_set.cases)

    for index, case in enumerate(
        evaluation_set.cases,
        start=1
    ):

        print("\n" + "=" * 60)

        print(
            f"Evaluation {index}/{total}"
        )

        print("Case:", case.case_id)

        print("Category:", case.category)

        print("Question:", case.question)

        try:

            result = runner.run(
                case.question
            )

            judgment = evaluate_case(
                llm=llm,
                definition=definition,
                case=case,
                result=result
            )

        except Exception as exc:

            judgment = JudgeResult(
                case_id=case.case_id,

                category=case.category,

                question=case.question,

                expected_status=case.expected_status,

                actual_status="error",

                actual_answer="",

                status_correct=False,

                outcome="error",

                failure_reasons=[
                    f"{type(exc).__name__}: {exc}"
                ],

                error_stage="evaluation_runner"
            )

        results.append(judgment)

        print("Answer:", judgment.actual_answer)

        print("Expected:", judgment.expected_status)

        print("Actual:", judgment.actual_status)

        print("Outcome:", judgment.outcome.upper())

        for reason in judgment.failure_reasons:

            print(" -", reason)

        # Save progress after every case

        if checkpoint_path is not None:

            save_partial_results(
                results,
                checkpoint_path
            )

        passed = sum(
            item.outcome == "pass"
            for item in results
        )

        print(
            f"Current passes: "
            f"{passed}/{len(results)}"
        )
        # Reduce API request frequency
        if index < total:
          time.sleep(10)

    return results
