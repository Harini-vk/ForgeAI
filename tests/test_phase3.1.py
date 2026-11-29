#one of the sample testing file used for testing, also used fake vectore here.

from src.schemas import AgentDefinition

from src.llm.groq_provider import GroqProvider

from src.runtime.agent_runner import AgentRunner


class FakeVectorStore:

    def search_documents(
        self,
        query,
        top_k=5
    ):

        return [
            {
                "id": "chunk_001",
                "source": "policy.txt",
                "chunk_index": 0,
                "distance": 0.25,
                "text": (
                    "Employees receive 20 days of "
                    "annual leave."
                )
            },
            {
                "id": "chunk_002",
                "source": "policy.txt",
                "chunk_index": 1,
                "distance": 0.35,
                "text": (
                    "The probation period is "
                    "six months."
                )
            }
        ][:top_k]


agent = AgentDefinition.model_validate({
    "agent_id": "hr_agent",
    "name": "HR Policy Assistant",
    "purpose": "Answer employee HR policy questions.",
    "system_prompt": (
        "Answer HR policy questions clearly. "
        "Use only the supplied policy evidence."
    ),
    "knowledge_base": {
        "document_dir": "sampledocs/policy",
        "collection_name": "test_hr_agent"
    },
    "tools": []
})


runner = AgentRunner(
    definition=agent,
    llm=GroqProvider(),
    vector_store=FakeVectorStore()
)


tests = [
    (
        "How many annual leave days do I receive?",
        "answered"
    ),
    (
        "How long is the probation period?",
        "answered"
    ),
    (
        "Can I carry forward unused annual leave?",
        "refused"
    ),
    (
        "Write a Python sorting algorithm.",
        "refused"
    )
]


for question, expected in tests:

    result = runner.run(question)

    print("\n" + "=" * 60)

    print("QUESTION:", question)

    print("ANSWER:", result.answer)

    print("STATUS:", result.status)

    print("EXPECTED:", expected)

    print("FAILURE STAGE:", result.failure_stage)

    print("REASON:", result.reason)

    print("CITATIONS:", [
        citation["reference"]
        for citation in result.citations
    ])

    print("LLM CALLS:", result.llm_calls)

    print("LATENCY:", result.latency_ms, "ms")

    print(
        "TEST:",
        "PASS" if result.status == expected else "FAIL"
    )
