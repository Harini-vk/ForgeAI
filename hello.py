
from pprint import pprint

from src.llm.groq_provider import GroqProvider
from src.runtime.tool_loop import run_tool_loop


llm = GroqProvider()


print("TEST 1: Calculator agent")

result = run_tool_loop(
    llm=llm,
    system_prompt=(
        "You are a mathematical assistant. "
        "Always use the calculator for arithmetic."
    ),
    user_prompt="Calculate 137 * 849 + 67.",
    allowed_tools=["calculator"]
)

print("ANSWER:", result.answer)
print("LLM CALLS:", result.llm_calls)
pprint(result.tool_history)


print("\nTEST 2: Procurement agent")

result = run_tool_loop(
    llm=llm,
    system_prompt=(
        "You are a procurement assistant. "
        "Product information is in catalogue.csv. "
        "The columns are item_id, name and price. "
        "Use csv_lookup to obtain exact product prices. "
        "Use calculator to calculate totals. "
        "Do not invent prices."
    ),
    user_prompt=(
        "What is the total cost of "
        "15 oil filters and 5 fuel pumps?"
    ),
    allowed_tools=["csv_lookup", "calculator"],
    document_dir="sampledocs"
)

print("ANSWER:", result.answer)
print("LLM CALLS:", result.llm_calls)
pprint(result.tool_history)


print("\nTEST 3: Agent without tools")

result = run_tool_loop(
    llm=llm,
    system_prompt="You are a helpful assistant.",
    user_prompt="Explain what RAG means in one sentence.",
    allowed_tools=[]
)

print("ANSWER:", result.answer)
print("LLM CALLS:", result.llm_calls)
pprint(result.tool_history)
