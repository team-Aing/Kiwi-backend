import logging
import re
import time
from collections.abc import Iterator, Mapping
from decimal import Decimal

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.providers.base import (
    InvalidProviderRequestError,
    Provider,
    ProviderAdapter,
    ProviderError,
    ProviderResult,
)
from app.providers.claude import ClaudeAdapter
from app.relay import VirtualKey, authenticate, get_adapters, get_billing
from app.schemas import ChatRequest, Remaining
from app.streaming import Settlement

# 어댑터가 없는 모델의 처리도 확인하려고, 키에는 허용해 둔다.
ALLOWED_MODELS = ("claude-haiku", "unknown-model", "gpt-test")
KEY = VirtualKey(key_id="key-1", allowed_models=ALLOWED_MODELS)
RESULT = ProviderResult(
    content="안녕하세요!", input_tokens=10, output_tokens=12, finish_reason="stop"
)
REMAINING = Remaining(total_usd=Decimal("4.20"), month_usd=Decimal("1.10"))
VALID_BODY = {
    "model": "claude-haiku",
    "messages": [{"role": "user", "content": "안녕"}],
    "max_tokens": 512,
}


class FakeAdapter:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.requests: list[ChatRequest] = []

    async def chat(self, request: ChatRequest) -> ProviderResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return RESULT


class FakeBilling:
    def __init__(self) -> None:
        self.calls: list[tuple[VirtualKey, str, ProviderResult]] = []

    async def settle(
        self, key: VirtualKey, model: str, result: ProviderResult
    ) -> Settlement:
        self.calls.append((key, model, result))
        return Settlement(cost_usd=Decimal("0.0001"), remaining=REMAINING)


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def serve(
    *,
    key: VirtualKey | None = None,
    adapter: ProviderAdapter | None = None,
    billing: FakeBilling | None = None,
    default_limit: int = 4096,
) -> TestClient:
    if key is not None:
        app.dependency_overrides[authenticate] = lambda: key
    if adapter is not None:
        app.dependency_overrides[get_adapters] = lambda: {Provider.CLAUDE: adapter}
    if billing is not None:
        app.dependency_overrides[get_billing] = lambda: billing
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, default_max_tokens_limit=default_limit
    )
    return TestClient(app)


def error_of(response_json: dict) -> dict:
    return response_json["error"]


def test_full_response_body() -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post("/v1/chat/completions", json=VALID_BODY)

    assert response.status_code == 200
    body = response.json()
    assert re.fullmatch(r"chatcmpl-[0-9a-f]{32}", body.pop("id"))
    assert abs(body.pop("created") - time.time()) < 60
    assert body == {
        "object": "chat.completion",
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
    assert adapter.requests[0].model == "claude-haiku"
    assert billing.calls == [(KEY, "claude-haiku", RESULT)]


@pytest.mark.parametrize(
    "body",
    [
        VALID_BODY,
        {"model": "claude-haiku", "messages": []},
    ],
    ids=["valid", "schema-invalid"],
)
def test_unauthenticated_request_gets_401(body: dict) -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(adapter=adapter, billing=billing)

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "message": "유효하지 않은 API 키입니다.",
            "type": "invalid_key",
            "param": None,
            "code": "invalid_key",
        }
    }
    assert adapter.requests == []
    assert billing.calls == []


def test_request_is_blocked_until_billing_is_ready() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter)

    response = client.post("/v1/chat/completions", json=VALID_BODY)

    assert response.status_code == 503
    assert error_of(response.json())["code"] == "not_ready"
    assert adapter.requests == []


def test_max_tokens_defaults_to_key_limit() -> None:
    adapter = FakeAdapter()
    client = serve(
        key=VirtualKey(
            key_id="key-1", allowed_models=ALLOWED_MODELS, max_tokens_limit=1000
        ),
        adapter=adapter,
        billing=FakeBilling(),
        default_limit=2048,
    )
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens"}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert adapter.requests[0].max_tokens == 1000


def test_max_tokens_defaults_to_server_limit_without_key_limit() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter, billing=FakeBilling(), default_limit=2048)
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens"}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert adapter.requests[0].max_tokens == 2048


def test_max_tokens_over_key_limit_is_rejected() -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(
        key=VirtualKey(
            key_id="key-1", allowed_models=ALLOWED_MODELS, max_tokens_limit=1000
        ),
        adapter=adapter,
        billing=billing,
    )

    response = client.post(
        "/v1/chat/completions", json=VALID_BODY | {"max_tokens": 1001}
    )

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert "1000" in error_of(response.json())["message"]
    assert adapter.requests == []
    assert billing.calls == []


def test_max_tokens_exactly_at_limit_is_allowed() -> None:
    adapter = FakeAdapter()
    client = serve(
        key=VirtualKey(
            key_id="key-1", allowed_models=ALLOWED_MODELS, max_tokens_limit=1000
        ),
        adapter=adapter,
        billing=FakeBilling(),
    )

    response = client.post(
        "/v1/chat/completions", json=VALID_BODY | {"max_tokens": 1000}
    )

    assert response.status_code == 200
    assert adapter.requests[0].max_tokens == 1000


def test_max_completion_tokens_reaches_adapter_as_max_tokens() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter, billing=FakeBilling())
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens"} | {
        "max_completion_tokens": 300
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert adapter.requests[0].max_tokens == 300
    assert adapter.requests[0].max_completion_tokens is None


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_limit_message_names_the_field_used(field: str) -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(
        key=VirtualKey(
            key_id="key-1", allowed_models=ALLOWED_MODELS, max_tokens_limit=1000
        ),
        adapter=adapter,
        billing=billing,
    )
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens"} | {field: 1001}

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    message = error_of(response.json())["message"]
    assert field in message
    assert "1000" in message
    assert adapter.requests == []
    assert billing.calls == []


def test_max_completion_tokens_equal_to_max_tokens_is_allowed() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter, billing=FakeBilling())

    response = client.post(
        "/v1/chat/completions", json=VALID_BODY | {"max_completion_tokens": 512}
    )

    assert response.status_code == 200
    assert adapter.requests[0].max_tokens == 512


def test_max_completion_tokens_different_from_max_tokens_is_rejected() -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post(
        "/v1/chat/completions", json=VALID_BODY | {"max_completion_tokens": 300}
    )

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert adapter.requests == []
    assert billing.calls == []


def test_zero_max_completion_tokens_is_rejected() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter, billing=FakeBilling())
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens"} | {
        "max_completion_tokens": 0
    }

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert adapter.requests == []


def test_streaming_is_rejected() -> None:
    adapter = FakeAdapter()
    client = serve(key=KEY, adapter=adapter, billing=FakeBilling())

    response = client.post("/v1/chat/completions", json=VALID_BODY | {"stream": True})

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert adapter.requests == []


@pytest.mark.parametrize(
    ("model", "status"),
    [("unknown-model", 403), ("gpt-test", 403)],
    ids=["unknown-model", "provider-without-adapter"],
)
def test_model_without_adapter_is_forbidden(model: str, status: int) -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post("/v1/chat/completions", json=VALID_BODY | {"model": model})

    assert response.status_code == status
    assert error_of(response.json())["code"] == "model_not_allowed"
    assert adapter.requests == []
    assert billing.calls == []


def test_invalid_provider_request_is_400() -> None:
    adapter = FakeAdapter(InvalidProviderRequestError("이미지는 지원하지 않습니다."))
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post("/v1/chat/completions", json=VALID_BODY)

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert error_of(response.json())["message"] == "이미지는 지원하지 않습니다."
    assert billing.calls == []


def test_provider_error_is_502_without_leaking_details() -> None:
    secret_detail = "upstream-detail-비밀XYZ"
    adapter = FakeAdapter(ProviderError(Provider.CLAUDE, secret_detail))
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post("/v1/chat/completions", json=VALID_BODY)

    assert response.status_code == 502
    assert error_of(response.json())["code"] == "provider_error"
    assert billing.calls == []
    assert secret_detail not in response.text


def test_validation_error_hides_input_values() -> None:
    adapter = FakeAdapter()
    billing = FakeBilling()
    client = serve(key=KEY, adapter=adapter, billing=billing)

    response = client.post(
        "/v1/chat/completions", json=VALID_BODY | {"max_tokens": "비밀내용"}
    )

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"
    assert error_of(response.json())["message"] == "잘못된 요청입니다: max_tokens"
    assert "비밀내용" not in response.text
    assert adapter.requests == []


def test_malformed_json_is_400() -> None:
    client = serve(key=KEY, adapter=FakeAdapter(), billing=FakeBilling())

    response = client.post(
        "/v1/chat/completions",
        content=b"{",
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "invalid_request"


def test_upstream_401_never_exposes_api_key(caplog: pytest.LogCaptureFixture) -> None:
    secret = "sk-ant-test-secret"
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            401,
            json={
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": f"invalid x-api-key: {secret}",
                },
            },
        )

    sdk = anthropic.AsyncAnthropic(
        api_key=secret,
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(
            transport=httpx2.MockTransport(handler)
        ),
    )
    adapters: Mapping[Provider, ProviderAdapter] = {Provider.CLAUDE: ClaudeAdapter(sdk)}
    client = serve(key=KEY, billing=FakeBilling())
    app.dependency_overrides[get_adapters] = lambda: adapters

    with caplog.at_level(logging.DEBUG):
        response = client.post("/v1/chat/completions", json=VALID_BODY)

    assert seen, "모의 전송 계층이 호출되지 않았다"
    assert any(secret in value for _, value in seen[0].headers.multi_items())
    assert response.status_code == 502
    assert secret not in response.text
    assert secret not in "\n".join(f"{k}: {v}" for k, v in response.headers.items())
    assert caplog.records, "DEBUG 로그가 하나도 남지 않아 검사가 의미 없다"
    assert secret not in caplog.text
