
# from pathlib import Path

# from src.llm.groq_provider import GroqProvider

# from src.schemas import (
#     AgentRequirements,
#     GroundabilityReport
# )

# from src.runtime.definition_io import (
#     load_agent_definition
# )

# from src.runtime.knowledge_base import (
#     prepare_knowledge_base
# )

# from src.runtime.agent_runner import AgentRunner

# from src.evaluation.eval_generator import (
#     generate_evaluation_set,
#     save_evaluation_set
# )

# from src.evaluation.eval_runner import run_evaluation

# from src.evaluation.scorecard import (
#     build_scorecard,
#     print_scorecard,
#     save_scorecard
# )

# from src.optimizer.optimization_loop import (
#     run_optimization_loop
# )

# from src.reporting.report_generator import (
#     generate_report
# )


# agent_dir = Path(
#     "artifacts/agents/hr_assistant_dce06367"
# )

# llm = GroqProvider()

# definition = load_agent_definition(
#     agent_dir / "agent.json"
# )

# requirements = AgentRequirements.model_validate_json(
#     (agent_dir / "requirements.json")
#     .read_text(encoding="utf-8")
# )

# groundability = GroundabilityReport.model_validate_json(
#     (agent_dir / "groundability.json")
#     .read_text(encoding="utf-8")
# )


# # Stage 5: Evaluation generation

# print("\nRESUMING STAGE 5")

# evaluation_set = generate_evaluation_set(
#     llm=llm,
#     definition=definition,
#     requirements=requirements,
#     groundability=groundability
# )

# save_evaluation_set(
#     evaluation_set,
#     agent_dir / "eval_set.json"
# )


# # Stage 6: Baseline evaluation

# print("\nRESUMING STAGE 6")

# vector_store = prepare_knowledge_base(
#     agent=definition,
#     rebuild=False
# )

# runner = AgentRunner(
#     definition=definition,
#     llm=llm,
#     vector_store=vector_store
# )

# results = run_evaluation(
#     llm=llm,
#     runner=runner,
#     definition=definition,
#     evaluation_set=evaluation_set,
#     checkpoint_path=(
#         agent_dir / "evaluation_results_0.json"
#     )
# )

# baseline = build_scorecard(
#     agent_id=definition.agent_id,
#     results=results,
#     iteration=0
# )

# save_scorecard(
#     baseline,
#     agent_dir / "scorecard_0.json"
# )

# print_scorecard(baseline)


# # Stage 7: Optimization

# print("\nRESUMING STAGE 7")

# final_definition, final_scorecard, logs = (
#     run_optimization_loop(
#         llm=llm,
#         definition=definition,
#         evaluation_set=evaluation_set,
#         baseline_scorecard=baseline,
#         output_dir=agent_dir,
#         max_iterations=0
#     )
# )


# # Stage 8: Report generation

# print("\nRESUMING STAGE 8")

# report_path = generate_report(
#     definition=final_definition,
#     requirements=requirements,
#     groundability=groundability,
#     evaluation_set=evaluation_set,
#     baseline=baseline,
#     final=final_scorecard,
#     logs=logs,
#     output_dir=agent_dir
# )

# print("\nPIPELINE COMPLETED")

# print("Report:", report_path)

# print(
#     f'python chat.py --agent '
#     f'"{agent_dir / "agent_final.json"}"'
# )


from pathlib import Path

from src.llm.groq_provider import GroqProvider

from src.schemas import (
    AgentRequirements,
    GroundabilityReport
)

from src.runtime.definition_io import (
    load_agent_definition
)

from src.runtime.knowledge_base import (
    prepare_knowledge_base
)

from src.runtime.agent_runner import AgentRunner

from src.evaluation.eval_generator import (
    load_evaluation_set
)

from src.evaluation.eval_runner import run_evaluation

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


agent_dir = Path(
    "artifacts/agents/hr_policy_assistant_10619957"
)

llm = GroqProvider()

definition = load_agent_definition(
    agent_dir / "agent.json"
)

requirements = AgentRequirements.model_validate_json(
    (agent_dir / "requirements.json")
    .read_text(encoding="utf-8")
)

groundability = GroundabilityReport.model_validate_json(
    (agent_dir / "groundability.json")
    .read_text(encoding="utf-8")
)

evaluation_set = load_evaluation_set(
    agent_dir / "eval_set.json"
)


# STAGE 6: BASELINE EVALUATION

print("\nRESUMING STAGE 6: BASELINE EVALUATION")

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
        agent_dir / "evaluation_results_0.json"
    )
)

baseline = build_scorecard(
    agent_id=definition.agent_id,
    results=results,
    iteration=0
)

save_scorecard(
    baseline,
    agent_dir / "scorecard_0.json"
)

print_scorecard(baseline)

if baseline.error_cases == baseline.total_cases:

    raise RuntimeError(
        "All evaluation cases failed with execution errors. "
        "Fix the runtime before optimization."
    )


# STAGE 7: OPTIMIZATION

print("\nRESUMING STAGE 7: OPTIMIZATION")

final_definition, final_scorecard, logs = (
    run_optimization_loop(
        llm=llm,
        definition=definition,
        evaluation_set=evaluation_set,
        baseline_scorecard=baseline,
        output_dir=agent_dir,
        max_iterations=3,
        target_pass_rate=0.8
    )
)


# STAGE 8: REPORT GENERATION

print("\nRESUMING STAGE 8: REPORT GENERATION")

report_path = generate_report(
    definition=final_definition,
    requirements=requirements,
    groundability=groundability,
    evaluation_set=evaluation_set,
    baseline=baseline,
    final=final_scorecard,
    logs=logs,
    output_dir=agent_dir
)

print("\n" + "=" * 60)
print("HR DEMONSTRATION COMPLETED")
print("=" * 60)

print(f"Baseline: {baseline.pass_rate:.1%}")
print(f"Final: {final_scorecard.pass_rate:.1%}")
print("Report:", report_path)

print("\nStart chatting:")

print(
    f'python chat.py --agent '
    f'"{agent_dir / "agent_final.json"}"'
)
