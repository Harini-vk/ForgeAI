import argparse
import sys

from src.llm.groq_provider import GroqProvider
from src.runtime.agent_runner import AgentRunner
from src.runtime.definition_io import load_agent_definition
from src.runtime.knowledge_base import prepare_knowledge_base

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="ForgeAI - Generic Agent Chat Runner"
    )

    parser.add_argument(
        "--agent",
        required=True,
        help="Path to the agent definition JSON file."
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the agent's knowledge base."
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Display agent execution diagnostics."
    )

    return parser.parse_args()

def display_debug(result) -> None:

    print("\n--- Execution Diagnostics ---")

    print("Status:", result.status)
    print("Failure stage:", result.failure_stage)
    print("Reason:", result.reason)
    print("Citations:", result.citations)

    print(
        "Retrieved sources:",
        [
            chunk.get("source")
            for chunk in result.retrieved_chunks
        ]
    )

    print(
        "Tools used:",
        [
            tool["name"]
            for tool in result.tool_history
        ]
    )

    print("LLM calls:", result.llm_calls)
    print("Latency:", result.latency_ms, "ms")

    print("-----------------------------")

def chat_loop(
    runner: AgentRunner,
    debug: bool = False
) -> None:

    print("\nType 'exit' or 'quit' to end the session.")

    while True:

        try:
            question = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break

        if question.lower() in {"exit", "quit"}:
            print("Session ended.")
            break

        if not question:
            continue

        result = runner.run(question)

        print(f"\nAgent: {result.answer}")

        if debug:
            display_debug(result)

def main() -> int:

    args = parse_args()

    try:

        definition = load_agent_definition(
            args.agent
        )

        print("\n========== ForgeAI ==========")
        print("Agent:", definition.name)
        print("Purpose:", definition.purpose)
        print("Tools:", definition.tools)

        print("\nPreparing knowledge base...")

        vector_store = prepare_knowledge_base(
            agent=definition,
            rebuild=args.rebuild
        )

        print(
            "Indexed chunks:",
            vector_store.count()
        )

        llm = GroqProvider()

        runner = AgentRunner(
            definition=definition,
            llm=llm,
            vector_store=vector_store
        )

    except Exception as exc:

        print(
            f"Initialization failed: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr
        )

        return 1

    print("\nAgent ready.")

    chat_loop(
        runner=runner,
        debug=args.debug
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())