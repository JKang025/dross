from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    text: str
    message: LLMMessage
    input_tokens: int
    output_tokens: int
    total_tokens: int
    raw: Any


class LLMProvider(Protocol):
    def complete(
        self,
        messages: Sequence[LLMMessage],
        model: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        ...


class OpenAIProvider:
    def __init__(self, *, api_key: Optional[str] = None) -> None:
        # If api_key is None, the SDK reads OPENAI_API_KEY from the environment.
        self.client: OpenAI = OpenAI(api_key=api_key)

    def complete(
        self,
        messages: Sequence[LLMMessage],
        model: str,
    ) -> LLMResponse:
        instructions: Optional[str] = None
        input_items: List[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system" and instructions is None:
                instructions = msg.content
                continue

            input_items.append(
                {
                    "role": msg.role,
                    "content": [{"type": "input_text", "text": msg.content}],
                }
            )

        response: Any = self.client.responses.create(
            model=model,
            instructions=instructions,
            input=input_items if input_items else "",
        )

        text: Optional[str] = getattr(response, "output_text", None)
        if not text:
            text = self._extract_text_fallback(response)

        usage: Any = getattr(response, "usage", None)
        input_tokens: int = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens: int = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens: int = int(getattr(usage, "total_tokens", input_tokens + output_tokens) or 0)

        text = text or ""
        message: LLMMessage = LLMMessage(role="assistant", content=text)
        return LLMResponse(
            text=text,
            message=message,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            raw=response,
        )

    @staticmethod
    def _extract_text_fallback(response: Any) -> str:
        parts: List[str] = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for content in getattr(item, "content", []) or []:
                if getattr(content, "type", None) == "output_text":
                    parts.append(getattr(content, "text", ""))
        return "".join(parts)
