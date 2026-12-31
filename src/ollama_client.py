"""Minimal local Ollama HTTP client using the native chat API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str
    num_ctx: int = 8192
    num_predict: int = 1024
    temperature: float = 0.1
    think: bool = False
    timeout_seconds: int = 180


class OllamaClient:
    def __init__(self, config: OllamaConfig) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")

    def health(self) -> str:
        try:
            response = requests.get(
                f"{self.base_url}/api/version",
                timeout=10,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise OllamaError(
                "无法连接本地 Ollama。请确认 Ollama 已在后台运行，"
                "地址为 "
                f"{self.base_url}。"
            ) from error
        return str(response.json().get("version", "unknown"))

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        default_response_format = {
            "type": "object",
            "properties": {
                "sufficient": {"type": "boolean"},
                "answer": {"type": "string"},
                "citations": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
            },
            "required": ["sufficient", "answer", "citations"],
        }
        selected_format = response_format or default_response_format
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "think": self.config.think,
            "format": selected_format,
            "options": {
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
                "num_predict": self.config.num_predict,
            },
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=(10, self.config.timeout_seconds),
            )
            response.raise_for_status()
            body = response.json()
        except requests.RequestException as error:
            raise OllamaError(
                "调用本地 Qwen 模型失败。请确认 "
                f"`{self.config.model}` 已通过 ollama list 显示，"
                "并检查 Ollama 日志。"
            ) from error
        content = body.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaError("Ollama 返回了空回答。")
        return content.strip()

