"""$0 quota-aware multi-model LLM bridge over ArchiveStore."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

from archive import ArchiveStore
from generation.llm_client import (
    GeminiProvider,
    LLMProvider,
    LLMQuotaError,
    LLMResponse,
)
from generation.redactor import SecretRedactor


DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)


@dataclass(frozen=True)
class ModelBudget:
    """Conservative daily request and token limits."""

    max_requests_per_day: int = 200
    max_tokens_per_day: int = 800_000
    safety_fraction: float = 0.80

    def __post_init__(self) -> None:
        if (
            type(self.max_requests_per_day) is not int
            or self.max_requests_per_day < 1
        ):
            raise ValueError(
                "max_requests_per_day must be a positive integer."
            )

        if (
            type(self.max_tokens_per_day) is not int
            or self.max_tokens_per_day < 1
        ):
            raise ValueError(
                "max_tokens_per_day must be a positive integer."
            )

        if (
            isinstance(self.safety_fraction, bool)
            or not isinstance(self.safety_fraction, (int, float))
            or not math.isfinite(float(self.safety_fraction))
            or not 0.0 < self.safety_fraction <= 1.0
        ):
            raise ValueError(
                "safety_fraction must be finite and in (0, 1]."
            )

    @property
    def effective_requests(self) -> int:
        return max(
            1,
            int(self.max_requests_per_day * self.safety_fraction),
        )

    @property
    def effective_tokens(self) -> int:
        return max(
            1,
            int(self.max_tokens_per_day * self.safety_fraction),
        )


def parse_gemini_models(raw: str | None = None) -> list[str]:
    """Parse ordered, unique model names from GEMINI_MODELS."""

    text = (
        raw
        if raw is not None
        else os.environ.get("GEMINI_MODELS", "")
    )

    seen: set[str] = set()
    models: list[str] = []

    for item in text.split(","):
        model = item.strip()

        if model and model not in seen:
            seen.add(model)
            models.append(model)

    return models or list(DEFAULT_GEMINI_MODELS)


def build_gemini_providers(
    *,
    models: Sequence[str] | None = None,
    api_key: str | None = None,
    redactor: SecretRedactor | None = None,
) -> list[GeminiProvider]:
    """Construct one Gemini provider per model in fallback order."""

    model_list = (
        list(models)
        if models is not None
        else parse_gemini_models()
    )

    if not model_list:
        raise ValueError("At least one Gemini model is required.")

    if any(
        not isinstance(model, str) or not model.strip()
        for model in model_list
    ):
        raise ValueError(
            "Every Gemini model must be a non-empty string."
        )

    key = (
        api_key
        if api_key is not None
        else os.environ.get("GEMINI_API_KEY", "")
    )

    masker = redactor or SecretRedactor(
        (key,) if key else ()
    )

    return [
        GeminiProvider(
            model=model.strip(),
            api_key=key,
            redactor=masker,
        )
        for model in model_list
    ]


class QuotaAwareLLMClient:
    """
    Sequential multi-model LLM client with persistent quota accounting.

    Use one shared quota_archive for all isolated strategy/seed runs.
    Each strategy/seed can still have its own separate ArchiveStore.

    The daily spend ceiling is shared across providers because
    ArchiveStore.within_daily_budget checks aggregate daily spend.

    Request and token limits are checked per provider/model.

    The archive budget check is not an atomic reservation. This
    implementation is intended for serial benchmark execution.
    """

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        quota_archive: ArchiveStore,
        *,
        budget: ModelBudget | None = None,
        redactor: SecretRedactor | None = None,
    ) -> None:
        if not providers:
            raise ValueError(
                "At least one LLMProvider must be configured."
            )

        for provider in providers:
            if not isinstance(
                getattr(provider, "name", None),
                str,
            ):
                raise TypeError(
                    "Every provider must expose a string name."
                )

            if not isinstance(
                getattr(provider, "model", None),
                str,
            ):
                raise TypeError(
                    "Every provider must expose a string model."
                )

            if not callable(
                getattr(provider, "generate", None)
            ):
                raise TypeError(
                    "Every provider must implement generate()."
                )

        self.providers = list(providers)
        self.quota_archive = quota_archive
        self.budget = budget or ModelBudget()

        self.redactor = (
            redactor
            or getattr(quota_archive, "redactor", None)
            or SecretRedactor()
        )

        self._cooled_down: set[tuple[str, str]] = set()

    @property
    def name(self) -> str:
        return self.providers[0].name

    @property
    def model(self) -> str:
        return self.providers[0].model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.4,
    ) -> LLMResponse:
        safe_prompt = self.redactor.redact(prompt)

        safe_system = (
            self.redactor.redact(system_prompt)
            if system_prompt
            else None
        )

        failures: list[str] = []

        for provider in self.providers:
            provider_key = (
                provider.name,
                provider.model,
            )

            if provider_key in self._cooled_down:
                failures.append(
                    f"{provider.name}/{provider.model}: cooled down"
                )
                continue

            # Check budget before making a provider request.
            try:
                allowed = (
                    self.quota_archive.within_daily_budget(
                        provider.name,
                        provider.model,
                        max_requests=self.budget.effective_requests,
                        max_tokens=self.budget.effective_tokens,
                        max_daily_usd=0.0,
                        allow_paid=False,
                        is_free_tier=True,
                        estimated_cost_usd=0.0,
                    )
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not verify persistent LLM quota budget."
                ) from exc

            if not allowed:
                failures.append(
                    f"{provider.name}/{provider.model}: daily cap reached"
                )
                continue

            try:
                response = provider.generate(
                    safe_prompt,
                    system_prompt=safe_system,
                    temperature=temperature,
                )

                if not isinstance(response, LLMResponse):
                    raise TypeError(
                        "Provider must return LLMResponse."
                    )

                if (
                    type(response.input_tokens) is not int
                    or response.input_tokens < 0
                    or type(response.output_tokens) is not int
                    or response.output_tokens < 0
                ):
                    raise ValueError(
                        "Provider returned invalid token counts."
                    )

                # IMPORTANT:
                # Account against the provider whose budget was checked.
                # Do not trust response.provider or response.model here.
                self.quota_archive.record_usage(
                    provider.name,
                    provider.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    quota_error=False,
                    is_free_tier=True,
                    estimated_cost_usd=0.0,
                )

                return response

            except LLMQuotaError as exc:
                self._cooled_down.add(provider_key)

                self.quota_archive.record_usage(
                    provider.name,
                    provider.model,
                    quota_error=True,
                    is_free_tier=True,
                    estimated_cost_usd=0.0,
                )

                failures.append(
                    self.redactor.redact(
                        f"{provider.name}/{provider.model}: quota ({exc})"
                    )
                )

            except Exception as exc:
                self.quota_archive.record_usage(
                    provider.name,
                    provider.model,
                    quota_error=False,
                    is_free_tier=True,
                    estimated_cost_usd=0.0,
                )

                failures.append(
                    self.redactor.redact(
                        f"{provider.name}/{provider.model}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                )

        raise LLMQuotaError(
            "All configured $0 providers unavailable: "
            + " | ".join(failures)
        )