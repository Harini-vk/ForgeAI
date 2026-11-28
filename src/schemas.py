
from typing import Literal
from pydantic import BaseModel, Field


ToolName = Literal[
    "calculator",
    "csv_lookup",
    "weather",
    "current_date"
]


class AgentPreview(BaseModel):

    name: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    tools: list[ToolName]
