
from pathlib import Path
from uuid import uuid4

from src.llm.groq_provider import GroqProvider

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


llm = GroqProvider()

brief = (
    "Build an HR assistant that answers employee "
    "questions about annual leave, probation, "
    "salary and promotions."
)

document_dir = "sampledocs/hr"


# Stage 1: Inspect documents

document_report = inspect_document_folder(
    document_dir
)


# Stage 2: Intake

requirements = run_intake(
    llm=llm,
    brief=brief,
    document_dir=document_dir,
    unattended=True
)


# Stage 3: Prepare inspection knowledge base

inspection_store = VectorStore(
    collection_name=f"inspection_{uuid4().hex[:12]}",
    db_path="artifacts/chroma_db",
    chunk_size=80,
    overlap=15
)

index_report = inspection_store.index_documents(
    document_dir
)

if index_report["errors"]:

    print("Indexing errors:", index_report["errors"])

if index_report["total_chunks"] == 0:

    raise ValueError(
        "No document chunks could be indexed."
    )


# Stage 4: Groundability assessment

groundability = run_groundability_guard(
    llm=llm,
    requirements=requirements,
    vector_store=inspection_store
)


# Stage 5: Agent generation

definition = generate_agent(
    llm=llm,
    requirements=requirements,
    groundability=groundability,
    document_report=document_report
)


# Stage 6: Save generated artifacts

output_dir = (
    Path("artifacts/agents")
    / definition.agent_id
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

(output_dir / "requirements.json").write_text(
    requirements.model_dump_json(indent=4),
    encoding="utf-8"
)

(output_dir / "groundability.json").write_text(
    groundability.model_dump_json(indent=4),
    encoding="utf-8"
)

agent_path = save_agent_definition(
    definition,
    output_dir / "agent.json"
)


# Stage 7: Display results

print("\n" + "=" * 60)

print("AGENT GENERATED SUCCESSFULLY")

print("=" * 60)

print(definition.model_dump_json(indent=4))

print("\nArtifacts saved to:", output_dir)

print("\nStart chatting using:")

print(f'python chat.py --agent "{agent_path}" --debug')
