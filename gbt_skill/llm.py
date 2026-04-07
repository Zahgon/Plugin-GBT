from __future__ import annotations

import json
import os
from typing import Any


try:
    from openai import OpenAI
except Exception:  # pragma: no cover - import guard for environments without deps
    OpenAI = None  # type: ignore[assignment]


def _load_default_api_key() -> str:
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        from api_info import OPENAI_API_KEY  # type: ignore

        return str(OPENAI_API_KEY).strip()
    except Exception:
        return ""


def resolve_analysis_model_name(raw: str | None) -> str:
    model = str(raw or "").strip()
    if not model:
        return ""
    if "/" not in model:
        return model
    provider, _, provider_model = model.partition("/")
    if provider.strip().lower() == "openai" and provider_model.strip():
        return provider_model.strip()
    return ""


class ModelClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or _load_default_api_key()
        self._client = OpenAI(api_key=self.api_key) if OpenAI and self.api_key else None

    @property
    def available(self) -> bool:
        return self._client is not None

    def complete_json(self, *, model: str, messages: list[dict[str, str]], temperature: float = 0.0) -> dict[str, Any]:
        if not self._client:
            raise RuntimeError("OpenAI client is unavailable")
        response = self._client.chat.completions.create(
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=messages,
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)
