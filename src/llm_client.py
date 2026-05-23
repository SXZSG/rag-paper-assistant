"""OpenAI-compatible LLM client."""

from dataclasses import dataclass
import os

from openai import OpenAI


@dataclass(frozen=True)
class LLMResponse:
    """LLM output plus metadata for UI rendering."""

    content: str
    prompt: str
    used_api: bool


class OpenAICompatibleClient:
    """Small wrapper around the OpenAI Python SDK for compatible APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ):
        self.api_key = (api_key or os.getenv("LLM_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "")).strip()
        self.model = (model or os.getenv("LLM_MODEL", "gpt-4o-mini")).strip()
        self.temperature = temperature

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str) -> LLMResponse:
        """Generate an answer, or return the prompt when no API key is set."""
        if not self.is_configured:
            return LLMResponse(content=prompt, prompt=prompt, used_api=False)

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = OpenAI(**client_kwargs)
        completion = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个只根据给定证据回答问题的科研论文阅读助手。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
        )
        content = completion.choices[0].message.content or ""
        return LLMResponse(content=content.strip(), prompt=prompt, used_api=True)

