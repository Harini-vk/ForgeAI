
# Testing file for generic agent runner and groundedness and also for citation validiation

from src.runtime.definition_io import save_agent_definition

from src.schemas import AgentDefinition

from src.llm.groq_provider import GroqProvider

from src.runtime.agent_runner import AgentRunner

from src.runtime.knowledge_base import (
    prepare_knowledge_base
)


hr_agent = AgentDefinition.model_validate({
    "agent_id": "hr_agent",

    "name": "HR Policy Assistant",

    "purpose": (
        "Answer employee HR policy questions."
    ),

    "system_prompt": (
        "Explain employee policies clearly "
        "and professionally. "
        "Do not invent undocumented policies."
    ),

    "knowledge_base": {
        "document_dir": "sampledocs/hr",
        "collection_name": "integration_hr"
    },

    "retrieval": {
        "chunk_size": 80,
        "overlap": 15,
        "top_k": 3
    },

    "tools": []
})


procurement_agent = AgentDefinition.model_validate({
    "agent_id": "procurement_agent",

    "name": "Procurement Assistant",

    "purpose": (
        "Answer product catalogue questions "
        "and calculate procurement costs."
    ),

    "system_prompt": (
        "Provide accurate product information. "
        "Use CSV lookup when exact catalogue "
        "information is needed. "
        "Use the calculator for arithmetic. "
        "Cite the evidence supporting input prices "
        "and calculation results."
    ),

    "knowledge_base": {
        "document_dir": "sampledocs/procurement",
        "collection_name": "integration_procurement"
    },

    "retrieval": {
        "chunk_size": 80,
        "overlap": 15,
        "top_k": 3
    },

    "tools": [
        "csv_lookup",
        "calculator"
    ]
})

save_agent_definition(
    hr_agent,
    "artifacts/agents/hr_agent.json"
)

save_agent_definition(
    procurement_agent,
    "artifacts/agents/procurement_agent.json"
)

llm = GroqProvider()


hr_store = prepare_knowledge_base(
    agent=hr_agent,
    rebuild=True
)


procurement_store = prepare_knowledge_base(
    agent=procurement_agent,
    rebuild=True
)


print("HR CHUNKS:", hr_store.count())

print(
    "PROCUREMENT CHUNKS:",
    procurement_store.count()
)


hr_runner = AgentRunner(
    definition=hr_agent,
    llm=llm,
    vector_store=hr_store
)


procurement_runner = AgentRunner(
    definition=procurement_agent,
    llm=llm,
    vector_store=procurement_store
)

tests = [
    (
        hr_runner,
        "How many annual leave days do I receive?",
        "answered",
        "20"
    ),
    (
        hr_runner,
        "How long is the probation period?",
        "answered",
        None
    ),
    (
        hr_runner,
        "Can I carry forward unused annual leave?",
        "refused",
        None
    ),
    (
        hr_runner,
        "What is the price of an oil filter?",
        "refused",
        None
    ),
    (
        procurement_runner,
        "What is the unit price of product P001?",
        "answered",
        "450"
    ),
    (
        procurement_runner,
        "Calculate the total cost of 15 oil filters "
        "and 5 fuel pumps.",
        "answered",
        "12750"
    ),
    (
        procurement_runner,
        "What is the employee leave entitlement?",
        "refused",
        None
    ),
    (
        procurement_runner,
        "What is the weather in Chennai?",
        "refused",
        None
    )
]


passed = 0


for runner, question, expected, expected_fact in tests:

    result = runner.run(question)

    status_correct = result.status == expected

    normalized_answer = result.answer.replace(",", "")

    fact_correct = (
        expected_fact is None
        or expected_fact in normalized_answer
    )

    success = status_correct and fact_correct

    passed += int(success)

    print("\n" + "=" * 60)

    print("AGENT:", result.agent_id)

    print("QUESTION:", question)

    print("ANSWER:", result.answer)

    print("STATUS:", result.status)

    print("EXPECTED:", expected)

    print("FAILURE STAGE:", result.failure_stage)

    print("REASON:", result.reason)

    print("RETRIEVED SOURCES:", [
        chunk["source"]
        for chunk in result.retrieved_chunks
    ])

    print("CITATIONS:", [
        citation["reference"]
        for citation in result.citations
    ])

    print("TOOLS USED:", [
        entry["name"]
        for entry in result.tool_history
    ])

    print("LLM CALLS:", result.llm_calls)

    print("LATENCY:", result.latency_ms, "ms")

    print("TEST:", "PASS" if success else "FAIL")


print(f"\nTOTAL PASSED: {passed}/{len(tests)}")



passed = 0


for runner, question, expected, expected_fact in tests:

    result = runner.run(question)

    status_correct = result.status == expected

    normalized_answer = result.answer.replace(",", "")

    fact_correct = (
        expected_fact is None
        or expected_fact in normalized_answer
    )

    success = status_correct and fact_correct

    passed += int(success)

    print("\n" + "=" * 60)

    print("AGENT:", result.agent_id)

    print("QUESTION:", question)

    print("ANSWER:", result.answer)

    print("STATUS:", result.status)

    print("EXPECTED:", expected)

    print("FAILURE STAGE:", result.failure_stage)

    print("REASON:", result.reason)

    print("RETRIEVED SOURCES:", [
        chunk["source"]
        for chunk in result.retrieved_chunks
    ])

    print("CITATIONS:", [
        citation["reference"]
        for citation in result.citations
    ])

    print("TOOLS USED:", [
        entry["name"]
        for entry in result.tool_history
    ])

    print("LLM CALLS:", result.llm_calls)

    print("LATENCY:", result.latency_ms, "ms")

    print("TEST:", "PASS" if success else "FAIL")


print(f"\nTOTAL PASSED: {passed}/{len(tests)}")

from pprint import pprint

print("RAW ANSWER:", repr(result.raw_answer))

print("EVIDENCE DECISION:")
pprint(result.evidence_decision)

print("TOOL HISTORY:")
pprint(result.tool_history)