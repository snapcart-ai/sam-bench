"""OpenAI-compatible API adapter for SAM-Bench evaluation.

Works with OpenAI, vLLM, Ollama, and any /v1/chat/completions endpoint.
"""

import os

import requests

from evaluation.adapters.base import BaseAdapter


class APIAdapter(BaseAdapter):
    """Adapter for OpenAI-compatible chat completion APIs.

    Args:
        model: Model name (e.g., 'gpt-4o-mini', 'llama3').
        api_base: API base URL. Defaults to env OPENAI_API_BASE or OpenAI.
        api_key: API key. Defaults to env OPENAI_API_KEY.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_base: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        **kwargs,
    ):
        self.model_name = model
        self.api_base = (
            api_base
            or os.environ.get("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        """Call the chat completions API."""
        url = f"{self.api_base.rstrip('/')}/chat/completions"

        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a shopping assistant AI. Always respond with valid JSON only.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        response = requests.post(url, json=payload, headers=headers, timeout=120)
        response.raise_for_status()

        data = response.json()
        return data["choices"][0]["message"]["content"]
