"""Free-tier-first LLM client abstractions with quota tracking and secret redaction."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import requests

from .redactor import SecretRedactor


class LLMQuotaError(RuntimeError):
    """Raised when a provider rejects a request due to quota or rate limits."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> LLMResponse: ...


def _is_quota_message(msg: str) -> bool:
    lower = msg.lower()
    return "429" in lower or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower


class GeminiProvider:
    """Primary client using the installed google-genai SDK."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        client_factory: Callable[[str], Any] | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        env_models = [m.strip() for m in os.environ.get("GEMINI_MODELS", "").split(",") if m.strip()]
        self._model = model or (env_models[0] if env_models else "gemini-2.5-flash")
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self._client_factory = client_factory
        self._redactor = redactor or SecretRedactor((self._api_key,))

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> LLMResponse:
        if not self._api_key and self._client_factory is None:
            raise LLMQuotaError("GEMINI_API_KEY is not configured.")
        t0 = time.perf_counter()
        try:
            from google import genai
            from google.genai import types

            client = self._client_factory(self._api_key) if self._client_factory else genai.Client(api_key=self._api_key)
            cfg = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_prompt or None,
            )
            resp = client.models.generate_content(model=self._model, contents=prompt, config=cfg)
        except Exception as exc:
            msg = self._redactor.redact(f"Gemini error ({type(exc).__name__}): {exc}")
            if _is_quota_message(msg):
                raise LLMQuotaError(msg) from exc
            raise RuntimeError(msg) from exc

        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return LLMResponse(
            text=getattr(resp, "text", None) or "",
            provider=self.name,
            model=self._model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class OpenAICompatibleProvider:
    """Portable OpenAI-compatible HTTP client (OpenRouter, Mistral, Groq, Ollama)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        provider_name: str = "openai_compatible",
        timeout_s: float = 45.0,
        post_fn: Callable[..., Any] | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._name = provider_name
        self._timeout_s = timeout_s
        self._post = post_fn or requests.post
        self._redactor = redactor or SecretRedactor((api_key,))

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = self._post(
                f"{self._base_url}/chat/completions",
                headers=headers,
                json={"model": self._model, "messages": messages, "temperature": temperature},
                timeout=self._timeout_s,
            )
            status = int(getattr(resp, "status_code", 200))
            if status == 429:
                raise LLMQuotaError(self._redactor.redact(f"{self._name} HTTP 429: {getattr(resp, 'text', '')[:300]}"))
            if status >= 400:
                raise RuntimeError(self._redactor.redact(f"{self._name} HTTP {status}: {getattr(resp, 'text', '')[:300]}"))
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
        except LLMQuotaError:
            raise
        except Exception as exc:
            msg = self._redactor.redact(f"{self._name} error ({type(exc).__name__}): {exc}")
            if _is_quota_message(msg):
                raise LLMQuotaError(msg) from exc
            raise RuntimeError(msg) from exc

        return LLMResponse(
            text=text or "",
            provider=self._name,
            model=self._model,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


@dataclass
class UsageLedger:
    requests_made: int = 0
    quota_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)


class MultiProviderLLMClient:
    """Tries configured providers in order, falling back on quota/provider errors."""

    def __init__(self, providers: Sequence[LLMProvider], redactor: SecretRedactor | None = None) -> None:
        if not providers:
            raise ValueError("At least one LLMProvider must be configured.")
        self.providers = list(providers)
        self.redactor = redactor or SecretRedactor()
        self.ledger = UsageLedger()

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> LLMResponse:
        safe_prompt = self.redactor.redact(prompt)
        safe_system = self.redactor.redact(system_prompt) if system_prompt else None
        failures: list[str] = []
        for provider in self.providers:
            self.ledger.requests_made += 1
            try:
                resp = provider.generate(safe_prompt, system_prompt=safe_system, temperature=temperature)
                self.ledger.input_tokens += resp.input_tokens
                self.ledger.output_tokens += resp.output_tokens
                return resp
            except LLMQuotaError as exc:
                self.ledger.quota_errors += 1
                msg = self.redactor.redact(f"{provider.name}/{provider.model}: {exc}")
                failures.append(msg)
                self.ledger.errors.append(msg)
            except Exception as exc:
                msg = self.redactor.redact(f"{provider.name}/{provider.model}: {exc}")
                failures.append(msg)
                self.ledger.errors.append(msg)
        raise RuntimeError("All LLM providers failed: " + " | ".join(failures))


def probe_provider(
    provider: LLMProvider,
    redactor: SecretRedactor | None = None,
) -> dict[str, Any]:
    """Send a minimal health probe with redacted error reporting."""
    masker = redactor or getattr(provider, "_redactor", None) or SecretRedactor()
    try:
        resp = provider.generate("Reply with OK.", temperature=0.0)
        return {
            "ok": True,
            "provider": resp.provider,
            "model": resp.model,
            "latency_ms": round(resp.latency_ms, 2),
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
        }
    except Exception as exc:
        safe_error = masker.redact(f"{type(exc).__name__}: {exc}")
        return {"ok": False, "provider": provider.name, "model": provider.model, "error": safe_error}