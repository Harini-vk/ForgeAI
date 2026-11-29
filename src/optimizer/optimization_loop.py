
import json

from pathlib import Path

from src.llm.base import BaseLLM

from src.runtime.agent_runner import AgentRunner

from src.runtime.knowledge_base import (
    prepare_knowledge_base
)

from src.runtime.definition_io import (
    save_agent_definition
)

from src.evaluation.eval_runner import (
    run_evaluation
)

from src.evaluation.scorecard import (
    build_scorecard,
    print_scorecard,
    save_scorecard
)

from src.optimizer.critic import (
    analyze_failures
)

from src.optimizer.optimizer import (
    propose_patch,
    apply_patch
)

from src.schemas import (
    AgentDefinition,
    EvalSet,
    Scorecard,
    IterationLog
)


def save_iteration_logs(
    logs: list[IterationLog],
    output_dir: Path
) -> None:

    path = output_dir / "iteration_logs.json"

    path.write_text(
        json.dumps(
            [
                log.model_dump(mode="json")
                for log in logs
            ],
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def run_optimization_loop(
    llm: BaseLLM,
    definition: AgentDefinition,
    evaluation_set: EvalSet,
    baseline_scorecard: Scorecard,
    output_dir: str | Path,
    max_iterations: int = 3,
    target_pass_rate: float = 1.0
) -> tuple[
    AgentDefinition,
    Scorecard,
    list[IterationLog]
]:

    if not 0 <= max_iterations <= 3:

        raise ValueError(
            "Maximum iterations must be between 0 and 3."
        )

    if not 0.0 <= target_pass_rate <= 1.0:

        raise ValueError(
            "Invalid target pass rate."
        )

    if not (
        definition.agent_id
        == evaluation_set.agent_id
        == baseline_scorecard.agent_id
    ):

        raise ValueError("Agent ID mismatch.")

    expected_ids = {
        case.case_id
        for case in evaluation_set.cases
    }

    baseline_ids = {
        result.case_id
        for result in baseline_scorecard.results
    }

    if (
        expected_ids != baseline_ids
        or len(baseline_scorecard.results)
        != len(evaluation_set.cases)
    ):

        raise ValueError(
            "Baseline does not match evaluation set."
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_definition = definition.model_copy(
        deep=True
    )

    best_scorecard = baseline_scorecard

    logs = []

    # Preserve the original agent

    save_agent_definition(
        definition,
        output_dir / "agent_original.json"
    )

    stop_reason = "Maximum iterations reached."

    for iteration in range(
        1,
        max_iterations + 1
    ):

        print("\n" + "=" * 60)

        print(
            f"OPTIMIZATION ITERATION {iteration}"
        )

        print("=" * 60)

        # Stop when target is achieved

        if (
            best_scorecard.pass_rate
            >= target_pass_rate
            and best_scorecard.error_cases == 0
        ):

            stop_reason = "Target pass rate achieved."

            print(stop_reason)

            break

        # Diagnose unsuccessful cases

        failures = analyze_failures(
            llm=llm,

            definition=best_definition,

            scorecard=best_scorecard,

            evaluation_set=evaluation_set
        )

        # Save all diagnoses, including infrastructure errors

        analysis_path = (
            output_dir
            / f"failure_analysis_{iteration}.json"
        )

        analysis_path.write_text(
            json.dumps(
                [
                    failure.model_dump(mode="json")
                    for failure in failures
                ],
                indent=4
            ),
            encoding="utf-8"
        )

        # Generate targeted patch

        try:

            patch = propose_patch(
                llm=llm,

                definition=best_definition,

                failures=failures
            )

        except Exception as exc:

            stop_reason = (
                f"Patch generation failed: {exc}"
            )

            print(stop_reason)

            break

        if (
            patch.prompt_addition is None
            and patch.top_k is None
        ):

            stop_reason = (
                "No actionable configuration changes."
            )

            print(stop_reason)

            break

        print("\nProposed patch:")

        print(patch.model_dump_json(indent=4))

        # Construct candidate agent

        candidate = apply_patch(
            definition=best_definition,

            patch=patch
        )

        save_agent_definition(
            candidate,

            output_dir
            / f"agent_iteration_{iteration}.json"
        )

        # Retrieval top_k changes do not require
        # rebuilding the existing document index.

        vector_store = prepare_knowledge_base(
            agent=candidate,
            rebuild=False
        )

        runner = AgentRunner(
            definition=candidate,
            llm=llm,
            vector_store=vector_store
        )

        # Evaluate using the same fixed dataset

        results = run_evaluation(
            llm=llm,

            runner=runner,

            definition=candidate,

            evaluation_set=evaluation_set,

            checkpoint_path=(
                output_dir
                / f"evaluation_results_{iteration}.json"
            )
        )

        candidate_scorecard = build_scorecard(
            agent_id=candidate.agent_id,

            results=results,

            iteration=iteration
        )

        save_scorecard(
            candidate_scorecard,

            output_dir
            / f"scorecard_{iteration}.json"
        )

        print_scorecard(candidate_scorecard)

        # Compare candidate against the best agent

        score_before = best_scorecard.pass_rate

        score_after = candidate_scorecard.pass_rate

        # Compare only cases successfully evaluated
        # in both runs to reduce rate-limit distortion.

        previous_results = {
            item.case_id: item
            for item in best_scorecard.results
            if item.outcome != "error"
        }

        comparable = [
            item
            for item in candidate_scorecard.results
            if (
                item.outcome != "error"
                and item.case_id in previous_results
            )
        ]

        previous_passes = sum(
            previous_results[item.case_id].outcome
            == "pass"
            for item in comparable
        )

        candidate_passes = sum(
            item.outcome == "pass"
            for item in comparable
        )

        accepted = (
            bool(comparable)
            and candidate_passes > previous_passes
            and score_after > score_before
            and candidate_scorecard.error_cases
            <= best_scorecard.error_cases
        )

        if accepted:

            reason = (
                "Candidate improved overall and "
                "comparable-case performance."
            )

            best_definition = candidate

            best_scorecard = candidate_scorecard

            print("\nPATCH ACCEPTED")

        else:

            reason = (
                "Candidate did not demonstrate "
                "sufficient comparable improvement. "
                "Previous agent retained."
            )

            print("\nPATCH REJECTED — ROLLBACK")

        log = IterationLog(
            iteration=iteration,

            failures=failures,

            patch=patch,

            score_before=score_before,

            score_after=score_after,

            accepted=accepted,

            reason=reason
        )

        logs.append(log)

        save_iteration_logs(
            logs,
            output_dir
        )

        if not accepted:

            stop_reason = (
                "Candidate rejected; "
                "optimization stopped."
            )

            break

    # Save the best-performing configuration

    save_agent_definition(
        best_definition,

        output_dir / "agent_final.json"
    )

    save_scorecard(
        best_scorecard,

        output_dir / "scorecard_final.json"
    )

    save_iteration_logs(
        logs,
        output_dir
    )

    (output_dir / "optimization_summary.json").write_text(
        json.dumps(
            {
                "stop_reason": stop_reason,
                "iterations_evaluated": len(logs),
                "baseline_pass_rate":
                    baseline_scorecard.pass_rate,
                "final_pass_rate":
                    best_scorecard.pass_rate,
                "accepted_iterations": sum(
                    log.accepted for log in logs
                )
            },
            indent=4
        ),
        encoding="utf-8"
    )

    print("\nOPTIMIZATION COMPLETED")

    print("Stop reason:", stop_reason)

    print(
        "Baseline pass rate:",
        f"{baseline_scorecard.pass_rate:.1%}"
    )

    print(
        "Final pass rate:",
        f"{best_scorecard.pass_rate:.1%}"
    )

    print("Iterations:", len(logs))

    return (
        best_definition,
        best_scorecard,
        logs
    )
