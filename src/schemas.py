
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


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


class RetrievalConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(default=80, ge=20, le=500)

    overlap: int = Field(default=15, ge=0)

    top_k: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def validate_overlap(self):

        if self.overlap >= self.chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size."
            )

        return self


class KnowledgeBaseConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    document_dir: str = Field(min_length=1)

    collection_name: str = Field(
        min_length=3,
        max_length=63,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$"
    )


class GenerationConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0
    )

    max_tokens: int = Field(
        default=2048,
        ge=128,
        le=4096
    )


class OutputContract(BaseModel):

    model_config = ConfigDict(extra="forbid")

    require_citations: bool = True

    refuse_unsupported: bool = True

    refusal_message: str = Field(
        default=(
            "I cannot answer this question "
            "using the available evidence."
        ),
        min_length=1
    )


class AgentDefinition(BaseModel):

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(
        min_length=3,
        max_length=63,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$"
    )

    name: str = Field(min_length=1)

    purpose: str = Field(min_length=1)

    system_prompt: str = Field(min_length=1)

    knowledge_base: KnowledgeBaseConfig

    retrieval: RetrievalConfig = Field(
        default_factory=RetrievalConfig
    )

    tools: list[ToolName] = Field(
        default_factory=list
    )

    output_contract: OutputContract = Field(
        default_factory=OutputContract
    )

    generation: GenerationConfig = Field(
        default_factory=GenerationConfig
    )
