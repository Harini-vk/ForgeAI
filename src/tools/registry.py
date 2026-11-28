
from dataclasses import dataclass
from typing import Callable, Any

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    ValidationError
)

from src.schemas import ToolName

from src.tools.calculator import calculate
from src.tools.csv_lookup import lookup_csv
from src.tools.current_date import get_current_date
from src.tools.weather import get_weather


class ToolArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class CalculatorArgs(ToolArguments):

    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic expression to evaluate."
    )


class CSVLookupArgs(ToolArguments):

    filename: str = Field(
        min_length=1,
        description="CSV filename inside the agent's knowledge base."
    )

    column: str = Field(
        min_length=1,
        description="Column name to search."
    )

    value: str = Field(
        min_length=1,
        description="Exact value to match in the column."
    )


class CurrentDateArgs(ToolArguments):

    pass


class WeatherArgs(ToolArguments):

    city: str = Field(
        min_length=1,
        max_length=100,
        description="Name of the city to get current weather for."
    )


@dataclass(frozen=True)
class ToolSpec:

    name: ToolName

    description: str

    args_model: type[BaseModel]

    handler: Callable[..., dict[str, Any]]

    requires_document_dir: bool = False

    def to_llm_schema(self) -> dict:

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema()
            }
        }


#Register all four tools
TOOL_REGISTRY: dict[ToolName, ToolSpec] = {

    "calculator": ToolSpec(
        name="calculator",
        description=(
            "Evaluate basic mathematical expressions. "
            "Use for arithmetic, quantities, prices, "
            "totals and percentage calculations."
        ),
        args_model=CalculatorArgs,
        handler=calculate
    ),

    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description=(
            "Find records in an authorized CSV document "
            "using an exact column-value match. "
            "Useful for product IDs, names and catalogue data."
        ),
        args_model=CSVLookupArgs,
        handler=lookup_csv,
        requires_document_dir=True
    ),

    "current_date": ToolSpec(
        name="current_date",
        description=(
            "Return the current date, day of the week "
            "and host system timezone."
        ),
        args_model=CurrentDateArgs,
        handler=get_current_date
    ),

    "weather": ToolSpec(
        name="weather",
        description=(
            "Get current temperature, humidity and "
            "wind speed for a named city using Open-Meteo."
        ),
        args_model=WeatherArgs,
        handler=get_weather
    )
}

#tooldiscovery and execution

def get_tool_schemas(
    allowed_tools: list[ToolName]
) -> list[dict]:

    schemas = []

    for name in dict.fromkeys(allowed_tools):

        if name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")

        spec = TOOL_REGISTRY[name]

        schemas.append(spec.to_llm_schema())

    return schemas


def execute_tool(
    name: str,
    arguments: dict,
    allowed_tools: list[ToolName],
    document_dir: str | None = None
) -> dict:

    # 1. Check whether the tool exists.
    if name not in TOOL_REGISTRY:
        return {
            "ok": False,
            "tool": name,
            "error": "Unknown tool."
        }

    # 2. Check agent authorization.
    if name not in allowed_tools:
        return {
            "ok": False,
            "tool": name,
            "error": "Tool is not authorized for this agent."
        }

    spec = TOOL_REGISTRY[name]

    try:

        # 3. Validate LLM-generated arguments.
        validated = spec.args_model.model_validate(arguments)

        kwargs = validated.model_dump()

        # 4. Inject trusted runtime context.
        if spec.requires_document_dir:

            if not document_dir:
                raise ValueError(
                    "Document directory is required."
                )

            kwargs["document_dir"] = document_dir

        # 5. Execute the registered Python function.
        result = spec.handler(**kwargs)

        # 6. Return a structured success response.
        return {
            "ok": True,
            "tool": name,
            "result": result
        }

    except ValidationError as exc:

        return {
            "ok": False,
            "tool": name,
            "error": f"Invalid tool arguments: {exc}"
        }

    except (ValueError, RuntimeError, OSError) as exc:

        return {
            "ok": False,
            "tool": name,
            "error": str(exc)
        }
