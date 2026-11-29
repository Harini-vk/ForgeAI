
from src.schemas import AgentDefinition

from src.runtime.definition_io import (
    save_agent_definition,
    load_agent_definition
)


agent = AgentDefinition.model_validate({
    "agent_id": "hr_agent",
    "name": "HR Policy Assistant",
    "purpose": "Answer employee HR policy questions.",
    "system_prompt": (
        "Answer HR policy questions using "
        "only the available evidence."
    ),
    "knowledge_base": {
        "document_dir": "sampledocs/hr",
        "collection_name": "integration_hr"
    },
    "tools": []
})


# Save the agent

path = save_agent_definition(
    definition=agent,
    file_path="artifacts/agents/hr_agent.json"
)

print("SAVED TO:", path)


# Load the agent

loaded_agent = load_agent_definition(path)

print("\nLOADED AGENT:")

print(
    loaded_agent.model_dump_json(indent=4)
)


# Verify that nothing was lost

assert agent == loaded_agent

print("\nSERIALIZATION TEST: PASS")
