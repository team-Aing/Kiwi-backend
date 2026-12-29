"""모델 이름으로 AI 회사와 어댑터를 고른다."""

from collections.abc import Mapping

from app.providers.base import Provider, ProviderAdapter

MODEL_PREFIXES = {
    "claude-": Provider.CLAUDE,
    "gpt-": Provider.OPENAI,
    "gemini-": Provider.GEMINI,
}


class UnsupportedModelError(Exception):
    """어느 회사 모델인지 모르거나, 그 회사의 어댑터가 아직 없다."""


def provider_for_model(model: str) -> Provider:
    for prefix, provider in MODEL_PREFIXES.items():
        if model.startswith(prefix):
            return provider
    raise UnsupportedModelError(model)


def select_adapter(
    model: str, adapters: Mapping[Provider, ProviderAdapter]
) -> ProviderAdapter:
    adapter = adapters.get(provider_for_model(model))
    if adapter is None:
        raise UnsupportedModelError(model)
    return adapter
