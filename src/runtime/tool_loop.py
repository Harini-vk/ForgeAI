
import json
from dataclasses import dataclass, field
from typing import Any

from src.llm.base import BaseLLM
from src.schemas import ToolName

from src.tools.registry import (
    get_tool_schemas,
    execute_tool
)


@dataclass
class ToolLoopResult:

    answer: str

    tool_history: list[dict] = field(
        default_factory=list
    )

    llm_calls: int = 0


def run_tool_loop(
    llm: BaseLLM,
    system_prompt: str,
    user_prompt: str,
    allowed_tools: list[ToolName],
    document_dir: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    max_rounds: int = 5
) -> ToolLoopResult:

    if max_rounds < 1:
        raise ValueError("max_rounds must be positive.")

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    tool_schemas = get_tool_schemas(allowed_tools)

    tool_history = []

    for round_number in range(1, max_rounds + 1):

        response = llm.chat(
            messages=messages,
            tools=tool_schemas,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # No tool request means the model has answered.
        if not response.tool_calls:

            if not response.content:
                raise RuntimeError("Agent returned no answer.")

            return ToolLoopResult(
                answer=response.content,
                tool_history=tool_history,
                llm_calls=round_number
            )

        # Prevent excessive tool execution.
        if len(response.tool_calls) > 4:
            raise RuntimeError(
                "Too many tool calls in a single round."
            )

        # Preserve the assistant's tool request.
        assistant_message = {
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments
                    }
                }
                for call in response.tool_calls
            ]
        }

        messages.append(assistant_message)

        # Execute each requested tool.
        for call in response.tool_calls:

            try:

                arguments = json.loads(call.arguments)

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be a JSON object."
                    )

                result = execute_tool(
                    name=call.name,
                    arguments=arguments,
                    allowed_tools=allowed_tools,
                    document_dir=document_dir
                )

            except (ValueError, TypeError) as exc:

                result = {
                    "ok": False,
                    "tool": call.name,
                    "error": f"Invalid tool request: {exc}"
                }

            # Record execution for debugging and evaluation.
            
            # Assign a unique evidence reference.
            reference = f"T{len(tool_history) + 1}"

            # Preserve execution details.
            tool_history.append({
                "reference": reference,
                "round": round_number,
                "tool_call_id": call.id,
                "name": call.name,
                "arguments": call.arguments,
                "result": result
            })

            # Return the evidence reference to the LLM.
            tool_message = {
                "reference": (
                    reference if result.get("ok") else None
                ),
                **result
            }

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(
                    tool_message,
                    ensure_ascii=False
                )
            })


    raise RuntimeError(
        "Agent exceeded the maximum execution rounds."
    )
