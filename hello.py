
from pathlib import Path

from src.llm.groq_provider import GroqProvider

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

from src.evaluation.eval_runner import (
    run_evaluation
)

from src.evaluation.scorecard import (
    build_scorecard,
    print_scorecard,
    save_scorecard
)


# Replace with your actual generated agent folder

agent_dir = Path(
    "artifacts/agents/hr_assistant_f9bfe509"
)


llm = GroqProvider()


# Load existing agent

definition = load_agent_definition(
    agent_dir / "agent.json"
)


# Load existing evaluation set

evaluation_set = load_evaluation_set(
    agent_dir / "eval_set.json"
)


# Prepare agent knowledge base

vector_store = prepare_knowledge_base(
    agent=definition,
    rebuild=False
)


# Initialize runtime

runner = AgentRunner(
    definition=definition,
    llm=llm,
    vector_store=vector_store
)


print("\nStarting baseline evaluation...")

print("Agent:", definition.name)

print("Cases:", len(evaluation_set.cases))


# Execute evaluation

results = run_evaluation(
    llm=llm,

    runner=runner,

    definition=definition,

    evaluation_set=evaluation_set,

    checkpoint_path=(
        agent_dir / "evaluation_results_0.json"
    )
)


# Build baseline scorecard

scorecard = build_scorecard(
    agent_id=definition.agent_id,
    results=results,
    iteration=0
)


print_scorecard(scorecard)


output_path = save_scorecard(
    scorecard,
    agent_dir / "scorecard_0.json"
)


print("\nScorecard saved to:", output_path)
