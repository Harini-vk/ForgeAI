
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

from src.llm.base import BaseLLM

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
            response = self.client.chat.completions.create(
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
                "Groq rejected the request."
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
