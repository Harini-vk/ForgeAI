
from abc import ABC, abstractmethod
#using and abstract base class, so every baseLLM will have to use this method. 

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:

    id: str

    name: str

    arguments: str


@dataclass
class LLMResponse:

    content: str | None = None

    tool_calls: list[ToolCall] = field(
        default_factory=list
    )

    finish_reason: str | None = None


class BaseLLM(ABC):

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = False
    ) -> str:
        pass


    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048
    ) -> LLMResponse:

        raise NotImplementedError


