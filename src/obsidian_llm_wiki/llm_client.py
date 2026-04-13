"""
Unified LLM client with Ollama and OpenAI-compatible support.

Priority:
1. Explicit OPENAI_API_BASE / OPENAI_BASE_URL / OPENROUTER_BASE_URL + API key
2. OPENROUTER_API_KEY -> OpenRouter default base
3. Fallback to Ollama-compatible local API

This preserves the existing generate()/embed_batch() surface expected by the
pipeline while allowing remote GPT/OpenRouter providers.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

log = logging.getLogger(__name__)

_STARTUP_HINT = (
    "No LLM provider is reachable. Configure one of:\n"
    "  - OpenRouter: OPENROUTER_API_KEY (+ optional OPENROUTER_BASE_URL, OPENAI_MODEL, OPENAI_FAST_MODEL, OPENAI_HEAVY_MODEL)\n"
    "  - OpenAI-compatible: OPENAI_API_KEY + OPENAI_API_BASE/OPENAI_BASE_URL\n"
    "  - Ollama: ollama serve + local models"
)


class OllamaError(Exception):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.provider = self._detect_provider(base_url)
        self._client = httpx.Client(timeout=timeout)

    def _detect_provider(self, base_url: str) -> str:
        if os.environ.get("OPENROUTER_API_KEY") and (
            os.environ.get("OPENROUTER_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or "openrouter.ai" in base_url
        ):
            return "openrouter"
        if os.environ.get("OPENAI_API_KEY") and (
            os.environ.get("OPENAI_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENROUTER_BASE_URL")
            or "/v1" in base_url
        ):
            return "openai-compatible"
        if "openrouter.ai" in base_url:
            return "openrouter"
        if "/v1" in base_url:
            return "openai-compatible"
        return "ollama"

    def _resolved_base_url(self) -> str:
        if self.provider == "openrouter":
            return (
                os.environ.get("OPENROUTER_BASE_URL")
                or os.environ.get("OPENAI_API_BASE")
                or os.environ.get("OPENAI_BASE_URL")
                or self.base_url
                or "https://openrouter.ai/api/v1"
            ).rstrip("/")
        if self.provider == "openai-compatible":
            return (
                os.environ.get("OPENAI_API_BASE")
                or os.environ.get("OPENAI_BASE_URL")
                or self.base_url
            ).rstrip("/")
        return self.base_url

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.provider == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
            if key:
                headers["Authorization"] = f"Bearer {key}"
            if os.environ.get("OPENROUTER_HTTP_REFERER"):
                headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
            if os.environ.get("OPENROUTER_X_TITLE"):
                headers["X-Title"] = os.environ["OPENROUTER_X_TITLE"]
        elif self.provider == "openai-compatible":
            key = os.environ.get("OPENAI_API_KEY")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def _map_model(self, model: str) -> str:
        fast = os.environ.get("OPENAI_FAST_MODEL") or os.environ.get("GPT_FAST_MODEL")
        heavy = os.environ.get("OPENAI_HEAVY_MODEL") or os.environ.get("GPT_HEAVY_MODEL")
        default = os.environ.get("OPENAI_MODEL") or os.environ.get("GPT_MODEL")
        if model in {"gemma4:e4b", "llama3.2:3b", "phi4-mini"} and fast:
            return fast
        if model in {"qwen2.5:14b", "llama3.1:8b", "mistral:7b"} and heavy:
            return heavy
        return default or model

    def healthcheck(self) -> bool:
        try:
            if self.provider in {"openrouter", "openai-compatible"}:
                base = self._resolved_base_url()
                resp = self._client.get(f"{base}/models", headers=self._headers())
                return resp.status_code == 200
            resp = self._client.get(f"{self.base_url}/api/tags")
            return resp.status_code == 200
        except Exception:
            return False

    def require_healthy(self) -> None:
        if not self.healthcheck():
            raise OllamaError(_STARTUP_HINT)

    def list_models(self) -> list[str]:
        if self.provider in {"openrouter", "openai-compatible"}:
            base = self._resolved_base_url()
            resp = self._client.get(f"{base}/models", headers=self._headers())
            resp.raise_for_status()
            return [m["id"] for m in resp.json().get("data", [])]
        resp = self._client.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]

    def list_models_detailed(self) -> list[dict[str, Any]]:
        try:
            if self.provider in {"openrouter", "openai-compatible"}:
                base = self._resolved_base_url()
                resp = self._client.get(f"{base}/models", headers=self._headers())
                resp.raise_for_status()
                data = resp.json().get("data", [])
                return [{"name": m.get("id", "unknown"), "size_gb": "remote"} for m in data]
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = resp.json().get("models", [])
            return [{"name": m["name"], "size_gb": f"{m.get('size', 0) / 1e9:.1f} GB"} for m in models]
        except Exception:
            return []

    def pull_model(self, model: str) -> None:
        if self.provider in {"openrouter", "openai-compatible"}:
            return
        import sys
        with self._client.stream(
            "POST", f"{self.base_url}/api/pull", json={"name": model}, timeout=600
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    print(f"\r{line}", end="", file=sys.stderr)
        print(file=sys.stderr)

    def generate(
        self,
        prompt: str,
        model: str,
        system: str = "",
        format: str | None = None,
        num_ctx: int = 8192,
        num_predict: int = -1,
    ) -> str:
        try:
            if self.provider in {"openrouter", "openai-compatible"}:
                base = self._resolved_base_url()
                chosen_model = self._map_model(model)
                body: dict[str, Any] = {
                    "model": chosen_model,
                    "messages": [],
                    "temperature": 0,
                }
                if system:
                    body["messages"].append({"role": "system", "content": system})
                body["messages"].append({"role": "user", "content": prompt})
                if format == "json":
                    body["response_format"] = {"type": "json_object"}
                resp = self._client.post(
                    f"{base}/chat/completions", headers=self._headers(), json=body
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]

            payload: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {"num_ctx": num_ctx, "num_predict": num_predict},
            }
            if format:
                payload["format"] = format
            resp = self._client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json()["response"]
        except httpx.ConnectError:
            raise OllamaError(_STARTUP_HINT)
        except httpx.TimeoutException as e:
            raise OllamaError(f"LLM request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            body = e.response.text[:800] if e.response is not None else ""
            raise OllamaError(f"LLM HTTP error: {e.response.status_code} {body}") from e

    def embed_batch(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        if not texts:
            return []
        if self.provider in {"openrouter", "openai-compatible"}:
            raise OllamaError("Embeddings are not configured for the current provider in this fork.")
        try:
            resp = self._client.post(
                f"{self.base_url}/api/embed", json={"model": model, "input": texts}
            )
            resp.raise_for_status()
        except httpx.ConnectError:
            raise OllamaError(_STARTUP_HINT)
        return resp.json()["embeddings"]

    def embed(self, text: str, model: str = "nomic-embed-text") -> list[float]:
        return self.embed_batch([text], model=model)[0]

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_) -> None:
        self.close()
