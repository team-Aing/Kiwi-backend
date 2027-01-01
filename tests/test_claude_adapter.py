import asyncio
import json
import logging
import traceback
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from app.config import Settings
from app.providers.base import (
    InvalidProviderRequestError,
    ProviderError,
    ProviderResult,
)
from app.providers.claude import ClaudeAdapter, create_claude_adapter
from app.providers.routing import UnsupportedModelError
from app.schemas import ChatRequest

API_KEY = "sk-ant-test-secret"
# 응답 본문에만 넣는다. 소스 코드에 그대로 찍히면 트레이스백 검사가 거짓 양성을 낸다.
RAW_BODY_MARKER = "원본 응답"
USER_QUESTION = "학생 질문 원문"

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_adapter(handler: Handler) -> tuple[ClaudeAdapter, list[httpx2.Request]]:
    calls: list[httpx2.Request] = []

    def recording_handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return handler(request)

    client = anthropic.AsyncAnthropic(
        api_key=API_KEY,
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(
            transport=httpx2.MockTransport(recording_handler)
        ),
    )
    return ClaudeAdapter(client), calls


def message_body(
    content: list[dict[str, Any]] | None = None,
    stop_reason: str | None = "end_turn",
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content
        if content is not None
        else [{"type": "text", "text": "안녕하세요"}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 12},
    }


def ok_handler(body: dict[str, Any]) -> Handler:
    return lambda request: httpx2.Response(200, json=body)


def chat_request(
    model: str = "claude-haiku",
    messages: list[dict[str, str]] | None = None,
    reasoning_effort: str | None = None,
) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=messages or [{"role": "user", "content": "안녕"}],
        max_tokens=512,
        reasoning_effort=reasoning_effort,
    )


def run(adapter: ClaudeAdapter, request: ChatRequest) -> ProviderResult:
    return asyncio.run(adapter.chat(request))


def test_request_body_and_key_sent_to_api() -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))
    request = chat_request(
        messages=[
            {"role": "system", "content": "규칙 A"},
            {"role": "system", "content": "규칙 B"},
            {"role": "user", "content": "안녕"},
        ]
    )

    run(adapter, request)

    assert len(calls) == 1
    assert calls[0].url.path == "/v1/messages"
    # SDK 2.25.0은 x-api-key가 아니라 Authorization: Bearer로 키를 보낸다.
    assert calls[0].headers["authorization"] == f"Bearer {API_KEY}"
    assert json.loads(calls[0].content) == {
        "model": "claude-haiku-5-5",
        "max_tokens": 512,
        "system": "규칙 A\n\n규칙 B",
        "messages": [{"role": "user", "content": "안녕"}],
        "thinking": {"type": "disabled"},
    }


def test_multi_turn_conversation_keeps_order() -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))
    request = chat_request(
        model="claude-sonnet",
        messages=[
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "3"},
        ],
    )

    run(adapter, request)

    body = json.loads(calls[0].content)
    assert body["model"] == "claude-sonnet-5-6"
    assert "system" not in body
    assert body["messages"] == [
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "3"},
    ]


@pytest.mark.parametrize(
    ("model", "reasoning_effort", "expected"),
    [
        ("claude-haiku", None, {"thinking": {"type": "disabled"}}),
        ("claude-haiku", "none", {"thinking": {"type": "disabled"}}),
        (
            "claude-haiku",
            "low",
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
        ),
        (
            "claude-haiku",
            "medium",
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}},
        ),
        (
            "claude-haiku",
            "high",
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
        ),
        ("claude-sonnet", None, {"output_config": {"effort": "low"}}),
        ("claude-sonnet", "low", {"output_config": {"effort": "low"}}),
        ("claude-sonnet", "medium", {"output_config": {"effort": "medium"}}),
        ("claude-sonnet", "high", {"output_config": {"effort": "high"}}),
    ],
)
def test_reasoning_effort_mapping(
    model: str, reasoning_effort: str | None, expected: dict[str, Any]
) -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))

    run(adapter, chat_request(model=model, reasoning_effort=reasoning_effort))

    body = json.loads(calls[0].content)
    actual = {k: body[k] for k in ("thinking", "output_config") if k in body}
    assert actual == expected
    for forbidden in ("temperature", "top_p", "top_k"):
        assert forbidden not in body


def test_sonnet_cannot_disable_thinking() -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))

    with pytest.raises(InvalidProviderRequestError):
        run(adapter, chat_request(model="claude-sonnet", reasoning_effort="none"))

    assert calls == []


def test_thinking_blocks_are_ignored_and_text_is_joined() -> None:
    body = message_body(
        content=[
            {"type": "thinking", "thinking": "속생각", "signature": "sig"},
            {"type": "text", "text": "가"},
            {"type": "text", "text": "나"},
        ]
    )
    adapter, _ = make_adapter(ok_handler(body))

    assert run(adapter, chat_request()) == ProviderResult("가나", 10, 12, "stop")


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
    ],
)
def test_stop_reason_mapping(stop_reason: str, finish_reason: str) -> None:
    adapter, _ = make_adapter(
        ok_handler(
            message_body(
                content=[{"type": "text", "text": "답"}], stop_reason=stop_reason
            )
        )
    )

    result = run(adapter, chat_request())

    assert result.finish_reason == finish_reason


@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens", "refusal"])
def test_empty_content_is_returned_for_settlement(stop_reason: str) -> None:
    adapter, _ = make_adapter(
        ok_handler(message_body(content=[], stop_reason=stop_reason))
    )

    assert run(adapter, chat_request()).content == ""


@pytest.mark.parametrize(
    "stop_reason",
    ["tool_use", "pause_turn", "schema_enforcement_failed", "unknown", None],
)
def test_unknown_stop_reason_is_settled_as_stop(
    stop_reason: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    adapter, calls = make_adapter(
        ok_handler(
            message_body(
                content=[{"type": "text", "text": "답"}], stop_reason=stop_reason
            )
        )
    )

    with caplog.at_level(logging.WARNING, logger="app.providers.claude"):
        result = run(adapter, chat_request())

    assert result == ProviderResult("답", 10, 12, "stop")
    assert len(calls) == 1
    assert f"Claude 알 수 없는 종료 사유: {stop_reason!r}" in caplog.text


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "system", "content": "규칙"}],
        [
            {"role": "assistant", "content": "안녕"},
            {"role": "user", "content": "질문"},
        ],
        [
            {"role": "user", "content": "질문"},
            {"role": "assistant", "content": "답"},
        ],
        [{"role": "user", "content": "   "}],
        [{"role": "system", "content": " "}, {"role": "user", "content": "안녕"}],
        [{"role": "user", "content": "안녕"}, {"role": "assistant", "content": "\n"}],
    ],
)
def test_invalid_conversation_is_rejected_before_call(
    messages: list[dict[str, str]],
) -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))

    with pytest.raises(InvalidProviderRequestError):
        run(adapter, chat_request(messages=messages))

    assert calls == []


@pytest.mark.parametrize(
    "model", ["claude-opus-5-6", "claude-unknown", "claude-haiku-5-5"]
)
def test_unknown_model_is_rejected_before_call(model: str) -> None:
    adapter, calls = make_adapter(ok_handler(message_body()))

    with pytest.raises(UnsupportedModelError):
        run(adapter, chat_request(model=model))

    assert calls == []


ERROR_BODY = {
    "type": "error",
    "error": {"type": "api_error", "message": "upstream failure"},
}


@pytest.mark.parametrize("status", [400, 401, 429, 500, 529])
def test_http_error_becomes_provider_error_without_retry(status: int) -> None:
    adapter, calls = make_adapter(
        lambda request: httpx2.Response(status, json=ERROR_BODY)
    )

    with pytest.raises(ProviderError) as info:
        run(adapter, chat_request())

    assert str(info.value) == "claude: API 오류"
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("error_cls", "expected"),
    [
        (httpx2.ReadTimeout, "claude: 응답 시간 초과"),
        (httpx2.ConnectError, "claude: 연결 오류"),
    ],
)
def test_transport_failures_become_provider_error(
    error_cls: type[Exception], expected: str
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise error_cls("network down", request=request)

    adapter, calls = make_adapter(handler)

    with pytest.raises(ProviderError) as info:
        run(adapter, chat_request())

    assert str(info.value) == expected
    assert len(calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(
            200, text="<html>점검 중</html>", headers={"content-type": "text/html"}
        ),
        httpx2.Response(
            200, text="not json{", headers={"content-type": "application/json"}
        ),
    ],
)
def test_non_json_success_body_is_provider_error(response: httpx2.Response) -> None:
    adapter, _ = make_adapter(lambda request: response)

    with pytest.raises(ProviderError):
        run(adapter, chat_request())


def test_key_and_raw_body_never_reach_logs_or_errors(caplog) -> None:
    for name in (None, "anthropic", "httpx2", "app.providers.claude"):
        caplog.set_level(logging.DEBUG, logger=name)
    leaky_body = {
        "type": "error",
        "error": {
            "type": "authentication_error",
            "message": f"key {API_KEY} {RAW_BODY_MARKER}",
        },
    }
    adapter, _ = make_adapter(
        lambda request: httpx2.Response(
            401, json=leaky_body, headers={"request-id": "req_1"}
        )
    )

    with pytest.raises(ProviderError) as info:
        run(
            adapter, chat_request(messages=[{"role": "user", "content": USER_QUESTION}])
        )
    error = info.value

    formatted = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    traceback_text = "".join(traceback.format_exception(error))
    for text in (caplog.text, formatted, str(error), repr(error), traceback_text):
        assert API_KEY not in text
        assert RAW_BODY_MARKER not in text
    assert any("Claude" in r.getMessage() for r in caplog.records)
    assert "req_1" in caplog.text
    own_records = [r for r in caplog.records if r.name == "app.providers.claude"]
    assert own_records
    assert all(USER_QUESTION not in r.getMessage() for r in own_records)


def test_key_is_absent_from_logs_on_success(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    adapter, _ = make_adapter(ok_handler(message_body()))

    run(adapter, chat_request(messages=[{"role": "user", "content": USER_QUESTION}]))

    formatted = "\n".join(logging.Formatter().format(r) for r in caplog.records)
    assert API_KEY not in caplog.text
    assert API_KEY not in formatted


def test_create_claude_adapter_uses_settings() -> None:
    settings = Settings(
        _env_file=None,
        anthropic_api_key=API_KEY,
        provider_timeout_seconds=7,
    )

    adapter = create_claude_adapter(settings)

    assert isinstance(adapter, ClaudeAdapter)
    assert adapter._client.api_key == API_KEY
    assert adapter._client.timeout == 7
    assert adapter._client.max_retries == 0
