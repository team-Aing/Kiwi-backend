import asyncio
import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.providers.base import Provider, ProviderResult
from app.providers.routing import (
    UnsupportedModelError,
    provider_for_model,
    select_adapter,
)
from app.schemas import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    Remaining,
    Usage,
)


class FakeAdapter:
    async def chat(self, request: ChatRequest) -> ProviderResult:
        return ProviderResult(
            content=request.messages[-1].content,
            input_tokens=10,
            output_tokens=12,
            finish_reason="stop",
        )


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("claude-haiku", Provider.CLAUDE),
        ("gpt-test", Provider.OPENAI),
        ("gemini-test", Provider.GEMINI),
    ],
)
def test_provider_for_model(model: str, provider: Provider) -> None:
    assert provider_for_model(model) is provider


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(UnsupportedModelError):
        provider_for_model("unknown")


def test_provider_without_adapter_is_rejected() -> None:
    with pytest.raises(UnsupportedModelError):
        select_adapter("gpt-test", {Provider.CLAUDE: FakeAdapter()})


def test_selected_adapter_returns_common_result() -> None:
    request = ChatRequest(
        model="claude-haiku",
        messages=[{"role": "user", "content": "안녕"}],
        max_tokens=512,
    )
    adapter = select_adapter(request.model, {Provider.CLAUDE: FakeAdapter()})

    assert asyncio.run(adapter.chat(request)) == ProviderResult("안녕", 10, 12, "stop")


@pytest.mark.parametrize(
    "change", [{"messages": []}, {"max_tokens": 0}, {"max_tokens": -1}]
)
def test_invalid_request_is_rejected(change: dict) -> None:
    body = {
        "model": "claude-haiku",
        "messages": [{"role": "user", "content": "안녕"}],
        "max_tokens": 512,
    }
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(body | change)


def test_max_tokens_can_be_omitted() -> None:
    request = ChatRequest(
        model="claude-haiku", messages=[{"role": "user", "content": "안녕"}]
    )

    assert request.max_tokens is None


def test_response_matches_api_spec() -> None:
    response = ChatResponse(
        id="chatcmpl-123",
        created=1798800000,
        model="claude-haiku",
        choices=[
            Choice(
                message=AssistantMessage(content="안녕하세요!"), finish_reason="stop"
            )
        ],
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=12,
            total_tokens=22,
            cost_usd=Decimal("0.0001"),
        ),
        remaining=Remaining(total_usd=Decimal("4.20"), month_usd=Decimal("1.10")),
    )

    assert json.loads(response.model_dump_json()) == {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1798800000,
        "model": "claude-haiku",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "안녕하세요!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "total_tokens": 22,
            "cost_usd": 0.0001,
        },
        "remaining": {"total_usd": 4.2, "month_usd": 1.1},
    }
