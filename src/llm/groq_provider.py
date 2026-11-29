
import os

from dotenv import load_dotenv
from groq import (
    Groq,
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    APIStatusError
)

import time
from groq import RateLimitError

from src.llm.base import BaseLLM, ToolCall, LLMResponse
from typing import Any

from src.llm.error_handling import (
    LLMRateLimitError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMTimeoutError,
    LLMRequestError,
    LLMServiceError
)


class GroqProvider(BaseLLM):

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise LLMAuthenticationError(
                "GROQ_API_KEY is missing from .env"
            )

        self.model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b"
        )

        self.client = Groq(
            api_key=api_key,
            timeout=30.0,
            max_retries=1
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = False
    ) -> str:

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        request = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens
        }

        if json_mode:
            request["response_format"] = {
                "type": "json_object"
            }

        try:
            response = self._create_completion(
                **request
            )

        except RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq rate limit exceeded."
            ) from exc

        except AuthenticationError as exc:
            raise LLMAuthenticationError(
                "Groq authentication failed."
            ) from exc

        except APITimeoutError as exc:
            raise LLMTimeoutError(
                "Groq request timed out."
            ) from exc

        except APIConnectionError as exc:
            raise LLMConnectionError(
                "Could not connect to Groq."
            ) from exc

        except BadRequestError as exc:
            raise LLMRequestError(
                 f"Groq rejected the request: {exc}"
            ) from exc

        except APIStatusError as exc:
            raise LLMServiceError(
                f"Groq service error: HTTP {exc.status_code}"
            ) from exc

        if not response.choices:
            raise LLMServiceError(
                "Groq returned an empty response."
            )

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise LLMServiceError(
                "Response exceeded the token budget."
            )

        answer = choice.message.content

        if not isinstance(answer, str) or not answer.strip():
            raise LLMServiceError(
                "Groq returned an empty answer."
            )

        return answer.strip()
    

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048
    ) -> LLMResponse:

        request_params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens
        }

        if tools:

            request_params["tools"] = tools

            request_params["tool_choice"] = "auto"

        response = self._create_completion(
            **request_params
        )

        if not response.choices:
            raise RuntimeError("LLM returned no choices.")

        choice = response.choices[0]

        if choice.finish_reason == "length":
            raise RuntimeError("LLM response was truncated.")

        message = choice.message

        tool_calls = []

        for call in message.tool_calls or []:

            tool_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments
                )
            )

        if not message.content and not tool_calls:
            raise RuntimeError("LLM returned an empty response.")

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason
        )

    
    def _create_completion(self, **kwargs):

        max_attempts = 5

        for attempt in range(max_attempts):

            try:

                return self.client.chat.completions.create(
                    **kwargs
                )

            except RateLimitError as exc:
                print(f"[Groq] Error details: {exc}")

                if attempt == max_attempts - 1:
                    raise

                wait_time = 15 * (2 ** attempt)

                print(
                    f"[Groq] Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)


