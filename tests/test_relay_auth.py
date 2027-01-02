"""학생 요청의 가상 키 인증과 모델 제한 테스트."""

from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.keys import (
    KeyRecord,
    KeySettings,
    generate_api_key,
    get_key_store,
    hash_api_key,
)
from app.main import app
from app.providers.base import Provider, ProviderResult
from app.relay import VirtualKey, get_adapters, get_billing
from app.schemas import ChatRequest, Remaining
from app.streaming import Settlement

API_KEY = generate_api_key()
BODY = {"model": "claude-haiku", "messages": [{"role": "user", "content": "안녕"}]}


class FakeKeyStore:
    def __init__(self) -> None:
        self.active: dict[str, KeyRecord] = {}

    async def find_active(self, key_hash: str) -> KeyRecord | None:
        return self.active.get(key_hash)


class FakeAdapter:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def chat(self, request: ChatRequest) -> ProviderResult:
        self.requests.append(request)
        return ProviderResult("안녕하세요", 10, 12, "stop")


class FakeBilling:
    def __init__(self) -> None:
        self.keys: list[VirtualKey] = []

    async def settle(
        self, key: VirtualKey, model: str, result: ProviderResult
    ) -> Settlement:
        self.keys.append(key)
        remaining = Remaining(total_usd=Decimal(1), month_usd=Decimal(1))
        return Settlement(cost_usd=Decimal("0.0001"), remaining=remaining)


@pytest.fixture
def store() -> FakeKeyStore:
    store = FakeKeyStore()
    settings = KeySettings(
        owner="1팀",
        total_limit_usd=Decimal(10),
        month_limit_usd=Decimal(3),
        allowed_models=("claude-haiku",),
        rate_limit_per_min=20,
        max_tokens_limit=1000,
    )
    store.active[hash_api_key(API_KEY)] = KeyRecord("k_1", settings)
    return store


@pytest.fixture
def adapter() -> FakeAdapter:
    return FakeAdapter()


@pytest.fixture
def billing() -> FakeBilling:
    return FakeBilling()


@pytest.fixture
def client(
    store: FakeKeyStore, adapter: FakeAdapter, billing: FakeBilling
) -> Iterator[TestClient]:
    app.dependency_overrides[get_key_store] = lambda: store
    app.dependency_overrides[get_adapters] = lambda: {Provider.CLAUDE: adapter}
    app.dependency_overrides[get_billing] = lambda: billing
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def send(client: TestClient, authorization: str | None, **extra: Any) -> Any:
    headers = {} if authorization is None else {"Authorization": authorization}
    return client.post("/v1/chat/completions", json=BODY | extra, headers=headers)


def assert_invalid_key(response: Any) -> None:
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_key"


def test_issued_key_passes_with_its_id_and_limit(
    client: TestClient, adapter: FakeAdapter, billing: FakeBilling
) -> None:
    response = send(client, f"Bearer {API_KEY}")

    assert response.status_code == 200
    assert billing.keys == [
        VirtualKey(
            key_id="k_1", allowed_models=("claude-haiku",), max_tokens_limit=1000
        )
    ]
    assert adapter.requests[0].max_tokens == 1000


def test_key_limit_is_enforced(client: TestClient, adapter: FakeAdapter) -> None:
    response = send(client, f"Bearer {API_KEY}", max_tokens=1001)

    assert response.status_code == 400
    assert adapter.requests == []


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        API_KEY,
        f"Basic {API_KEY}",
        f"Bearer {generate_api_key()}",
        f"Bearer {API_KEY}x",
        f"Bearer {API_KEY.removeprefix('vk-')}",
        f"Bearer {hash_api_key(API_KEY)}",
    ],
    ids=[
        "no-header",
        "empty",
        "no-key",
        "blank-key",
        "no-scheme",
        "basic",
        "unknown-key",
        "extra-char",
        "no-prefix",
        "hash",
    ],
)
def test_invalid_key_is_rejected_before_provider_call(
    client: TestClient, adapter: FakeAdapter, authorization: str | None
) -> None:
    assert_invalid_key(send(client, authorization))
    assert adapter.requests == []


def test_revoked_key_is_blocked_on_next_request(
    client: TestClient, store: FakeKeyStore, adapter: FakeAdapter
) -> None:
    assert send(client, f"Bearer {API_KEY}").status_code == 200

    store.active.clear()

    assert_invalid_key(send(client, f"Bearer {API_KEY}"))
    assert len(adapter.requests) == 1


def test_without_store_missing_key_is_401_and_sent_key_is_503(
    client: TestClient, adapter: FakeAdapter
) -> None:
    del app.dependency_overrides[get_key_store]

    assert_invalid_key(send(client, None))
    response = send(client, f"Bearer {API_KEY}")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_configured"
    assert adapter.requests == []


@pytest.mark.parametrize(
    "model",
    ["claude-sonnet", "gpt-test", "claude-haiku ", "CLAUDE-HAIKU", "claude-haiku-5-5"],
)
def test_model_not_allowed_is_rejected_without_cost(
    client: TestClient, adapter: FakeAdapter, billing: FakeBilling, model: str
) -> None:
    response = send(client, f"Bearer {API_KEY}", model=model)

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "model_not_allowed"
    assert adapter.requests == []
    assert billing.keys == []


def test_changed_allowed_models_apply_to_next_request(
    client: TestClient, store: FakeKeyStore
) -> None:
    def status(model: str) -> int:
        return send(client, f"Bearer {API_KEY}", model=model).status_code

    assert (status("claude-haiku"), status("claude-sonnet")) == (200, 403)

    key_hash = hash_api_key(API_KEY)
    record = store.active[key_hash]
    settings = replace(record.settings, allowed_models=("claude-sonnet",))
    store.active[key_hash] = replace(record, settings=settings)

    assert (status("claude-haiku"), status("claude-sonnet")) == (403, 200)
