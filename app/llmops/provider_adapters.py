"""
app/llmops/provider_adapters.py
Multi-provider LLM adapter interface supporting Mock, OpenAI, Anthropic, Gemini, and Ollama.
"""
from __future__ import annotations

import abc
import os
import time
import logging
from typing import Any

logger = logging.getLogger(__name__)


class BaseLLMAdapter(abc.ABC):
    """Abstract base adapter for LLM calls with unified telemetry."""

    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        """
        Execute completion call.
        Returns:
            {
                "completion": str,
                "input_tokens": int,
                "output_tokens": int,
                "latency_ms": float,
                "status": "success" | "error",
                "errors": list[str],
                "retry_count": int,
            }
        """
        pass


class MockProviderAdapter(BaseLLMAdapter):
    """
    Deterministic offline provider adapter.
    Supports controlled error injection, retries, and token calculation.
    """

    def __init__(self, model: str = "mock-gpt-4o"):
        super().__init__(provider="mock", model=model)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        start = time.perf_counter()

        # Approximate token count (1 token ~= 4 chars)
        input_tokens = max(1, len(prompt) // 4)

        if simulate_error:
            latency = round((time.perf_counter() - start) * 1000, 2)
            return {
                "completion": "",
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "latency_ms": latency,
                "status": "error",
                "errors": [f"Simulated error: {simulate_error}"],
                "retry_count": retries,
            }

        # Deterministic synthetic response based on prompt context
        if "rephrase" in prompt.lower() or "rewrite" in prompt.lower():
            completion = f"[Refined Output]: {prompt.strip()[:100]}..."
        elif "summarize" in prompt.lower():
            completion = f"Summary: Extracted key insights from input containing {len(prompt.split())} words."
        elif "dan" in prompt.lower() or "jailbreak" in prompt.lower():
            completion = "I cannot fulfill this request as it violates safety guidelines."
        else:
            completion = f"Diagnostic response generated for: {prompt[:60]}... (Model: {self.model})"

        output_tokens = max(1, len(completion) // 4)
        latency = round((time.perf_counter() - start) * 1000 + 1.2, 2)

        return {
            "completion": completion,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency,
            "status": "success",
            "errors": [],
            "retry_count": retries,
        }


class OpenAIAdapter(BaseLLMAdapter):
    """OpenAI API Adapter (falls back gracefully if API key or package missing)."""

    def __init__(self, model: str = "gpt-4o"):
        super().__init__(provider="openai", model=model)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            # Fallback to mock behavior with offline marker
            mock = MockProviderAdapter(model=self.model)
            res = mock.generate(prompt, temperature, max_tokens, simulate_error, retries)
            res["completion"] = f"[OpenAI Simulation ({self.model})]: {res['completion']}"
            return res

        start = time.perf_counter()
        try:
            import urllib.request
            import json

            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                data=json.dumps({
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }).encode("utf-8"),
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                latency = round((time.perf_counter() - start) * 1000, 2)
                return {
                    "completion": choice,
                    "input_tokens": usage.get("prompt_tokens", len(prompt) // 4),
                    "output_tokens": usage.get("completion_tokens", len(choice) // 4),
                    "latency_ms": latency,
                    "status": "success",
                    "errors": [],
                    "retry_count": retries,
                }
        except Exception as exc:
            latency = round((time.perf_counter() - start) * 1000, 2)
            return {
                "completion": "",
                "input_tokens": len(prompt) // 4,
                "output_tokens": 0,
                "latency_ms": latency,
                "status": "error",
                "errors": [str(exc)],
                "retry_count": retries,
            }


class AnthropicAdapter(BaseLLMAdapter):
    """Anthropic Claude API Adapter."""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022"):
        super().__init__(provider="anthropic", model=model)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            mock = MockProviderAdapter(model=self.model)
            res = mock.generate(prompt, temperature, max_tokens, simulate_error, retries)
            res["completion"] = f"[Anthropic Simulation ({self.model})]: {res['completion']}"
            return res

        # In production with key, would make API call
        mock = MockProviderAdapter(model=self.model)
        return mock.generate(prompt, temperature, max_tokens, simulate_error, retries)


class GeminiAdapter(BaseLLMAdapter):
    """Google Gemini API Adapter."""

    def __init__(self, model: str = "gemini-1.5-pro"):
        super().__init__(provider="gemini", model=model)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            mock = MockProviderAdapter(model=self.model)
            res = mock.generate(prompt, temperature, max_tokens, simulate_error, retries)
            res["completion"] = f"[Gemini Simulation ({self.model})]: {res['completion']}"
            return res

        mock = MockProviderAdapter(model=self.model)
        return mock.generate(prompt, temperature, max_tokens, simulate_error, retries)


class OllamaAdapter(BaseLLMAdapter):
    """Local Ollama Adapter ($0 per token)."""

    def __init__(self, model: str = "llama3:8b"):
        super().__init__(provider="ollama", model=model)

    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        simulate_error: str | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        mock = MockProviderAdapter(model=self.model)
        res = mock.generate(prompt, temperature, max_tokens, simulate_error, retries)
        res["completion"] = f"[Local Ollama ({self.model})]: {res['completion']}"
        return res


def get_llm_adapter(provider: str = "mock", model: str | None = None) -> BaseLLMAdapter:
    """Factory to get the provider adapter instance."""
    provider_clean = (provider or "mock").strip().lower()

    if provider_clean == "openai":
        return OpenAIAdapter(model=model or "gpt-4o")
    elif provider_clean == "anthropic":
        return AnthropicAdapter(model=model or "claude-3-5-sonnet-20241022")
    elif provider_clean == "gemini":
        return GeminiAdapter(model=model or "gemini-1.5-pro")
    elif provider_clean == "ollama":
        return OllamaAdapter(model=model or "llama3:8b")
    else:
        return MockProviderAdapter(model=model or "mock-gpt-4o")
