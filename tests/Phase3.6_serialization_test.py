from pathlib import Path
from src.schemas import AgentDefinition

#saving agents in /artifacts/agents
def save_agent_definition(
    definition: AgentDefinition,
    file_path: str | Path
) -> Path:

    path = Path(file_path)

    if path.suffix.lower() != ".json":
        raise ValueError(
            "Agent definition must be a JSON file."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        definition.model_dump_json(indent=4),
        encoding="utf-8"
    )

    return path
#here to load the agent's details also it is validated 
def load_agent_definition(
    file_path: str | Path
) -> AgentDefinition:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Agent definition not found: {path}"
        )

    if path.suffix.lower() != ".json":
        raise ValueError(
            "Agent definition must be a JSON file."
        )

    content = path.read_text(
        encoding="utf-8"
    )

    return AgentDefinition.model_validate_json(
        content
    )
