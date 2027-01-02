import asyncio
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.admin.auth import require_admin
from app.admin.keys import get_key_usage_reader
from app.keys import (
    KeyRecord,
    KeySettings,
    find_key,
    generate_api_key,
    get_key_store,
    hash_api_key,
)
from app.main import app

VALID_BODY: dict[str, Any] = {
    "owner": "1팀",
    "total_limit_usd": 10,
    "month_limit_usd": 3,
    "allowed_models": ["claude-haiku"],
    "rate_limit_per_min": 20,
    "max_tokens_limit": 4096,
}


class FakeKeyStore:
    def __init__(self) -> None:
        self.saved: dict[str, KeyRecord] = {}
        self.revoked: set[str] = set()

    async def create(self, key_hash: str, settings: KeySettings) -> str:
        key_id = f"k_{len(self.saved) + 1}"
        self.saved[key_hash] = KeyRecord(key_id, settings)
        return key_id

    async def find_active(self, key_hash: str) -> KeyRecord | None:
        record = self.saved.get(key_hash)
        if record is None or record.key_id in self.revoked:
            return None
        return record

    async def list_all(self) -> list[KeyRecord]:
        return [
            replace(record, status="revoked")
            if record.key_id in self.revoked
            else record
            for record in self.saved.values()
        ]

    async def revoke(self, key_id: str) -> bool:
        if all(record.key_id != key_id for record in self.saved.values()):
            return False
        self.revoked.add(key_id)
        return True


class FakeUsageReader:
    def __init__(self, used: dict[str, Decimal]) -> None:
        self.used = used

    async def total_used_by_key(self) -> dict[str, Decimal]:
        return self.used


def use_usage(used: dict[str, Decimal]) -> None:
    app.dependency_overrides[get_key_usage_reader] = lambda: FakeUsageReader(used)


@pytest.fixture
def store() -> FakeKeyStore:
    return FakeKeyStore()


@pytest.fixture
def client(store: FakeKeyStore) -> Iterator[TestClient]:
    app.dependency_overrides[require_admin] = lambda: None
    app.dependency_overrides[get_key_store] = lambda: store
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_create_returns_key_and_saves_settings(
    client: TestClient, store: FakeKeyStore
) -> None:
    response = client.post("/admin/keys", json=VALID_BODY)

    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body.keys() == {"key_id", "api_key"}
    assert body["key_id"] == "k_1"
    assert body["api_key"].startswith("vk-")
    assert store.saved[hash_api_key(body["api_key"])].settings == KeySettings(
        owner="1팀",
        total_limit_usd=Decimal(10),
        month_limit_usd=Decimal(3),
        allowed_models=("claude-haiku",),
        rate_limit_per_min=20,
        max_tokens_limit=4096,
    )


def test_store_never_receives_raw_key(client: TestClient, store: FakeKeyStore) -> None:
    api_key = client.post("/admin/keys", json=VALID_BODY).json()["api_key"]

    assert api_key.removeprefix("vk-") not in repr(store.saved)


def test_omitted_max_tokens_limit_is_saved_as_none(
    client: TestClient, store: FakeKeyStore
) -> None:
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens_limit"}

    assert client.post("/admin/keys", json=body).status_code == 201
    [record] = store.saved.values()
    assert record.settings.max_tokens_limit is None


@pytest.mark.parametrize(
    "field",
    [
        "owner",
        "total_limit_usd",
        "month_limit_usd",
        "allowed_models",
        "rate_limit_per_min",
    ],
)
def test_missing_field_is_rejected(
    client: TestClient, store: FakeKeyStore, field: str
) -> None:
    body = {k: v for k, v in VALID_BODY.items() if k != field}

    assert_rejected(client.post("/admin/keys", json=body), store)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("owner", "  "),
        ("owner", "가" * 101),
        ("total_limit_usd", 0),
        ("total_limit_usd", 1.005),
        ("total_limit_usd", "NaN"),
        ("month_limit_usd", -1),
        ("month_limit_usd", 10.01),
        ("allowed_models", []),
        ("allowed_models", ["claude-haiku", "unknown"]),
        ("rate_limit_per_min", 0),
        ("max_tokens_limit", 0),
    ],
)
def test_invalid_value_is_rejected(
    client: TestClient, store: FakeKeyStore, field: str, value: Any
) -> None:
    response = client.post("/admin/keys", json=VALID_BODY | {field: value})

    assert_rejected(response, store)


def test_unknown_field_is_rejected_and_named(
    client: TestClient, store: FakeKeyStore
) -> None:
    body = {k: v for k, v in VALID_BODY.items() if k != "max_tokens_limit"}

    response = client.post("/admin/keys", json=body | {"max_token_limit": 100})

    assert_rejected(response, store)
    assert "max_token_limit" in response.json()["error"]["message"]


def test_month_limit_equal_to_total_is_allowed(client: TestClient) -> None:
    response = client.post("/admin/keys", json=VALID_BODY | {"month_limit_usd": 10})

    assert response.status_code == 201


def test_duplicate_models_are_saved_once_in_order(
    client: TestClient, store: FakeKeyStore
) -> None:
    models = ["claude-sonnet", "claude-haiku", "claude-sonnet"]

    response = client.post("/admin/keys", json=VALID_BODY | {"allowed_models": models})

    assert response.status_code == 201
    [record] = store.saved.values()
    assert record.settings.allowed_models == ("claude-sonnet", "claude-haiku")


def assert_rejected(response: Any, store: FakeKeyStore) -> None:
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
    assert store.saved == {}


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer arbitrary"}])
def test_without_admin_login_is_unauthorized(
    client: TestClient, store: FakeKeyStore, headers: dict[str, str]
) -> None:
    del app.dependency_overrides[require_admin]

    response = client.post("/admin/keys", json=VALID_BODY, headers=headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert store.saved == {}


def test_store_not_connected_gives_503(client: TestClient) -> None:
    del app.dependency_overrides[get_key_store]

    response = client.post("/admin/keys", json=VALID_BODY)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_configured"


def test_generated_keys_are_unique() -> None:
    assert len({generate_api_key() for _ in range(100)}) == 100


def test_find_key_accepts_only_active_issued_keys(
    client: TestClient, store: FakeKeyStore
) -> None:
    issued = client.post("/admin/keys", json=VALID_BODY).json()

    def find(api_key: str) -> KeyRecord | None:
        return asyncio.run(find_key(api_key, store))

    record = find(issued["api_key"])
    assert record is not None
    assert record.key_id == issued["key_id"]
    assert find(generate_api_key()) is None
    assert find(issued["api_key"].removeprefix("vk-")) is None
    assert find("") is None

    store.revoked.add(issued["key_id"])
    assert find(issued["api_key"]) is None


def test_revoke_blocks_only_that_key_and_keeps_record(
    client: TestClient, store: FakeKeyStore
) -> None:
    first = client.post("/admin/keys", json=VALID_BODY).json()
    second = client.post("/admin/keys", json=VALID_BODY).json()

    response = client.delete(f"/admin/keys/{first['key_id']}")

    assert response.status_code == 204
    assert response.content == b""
    assert asyncio.run(find_key(first["api_key"], store)) is None
    assert asyncio.run(find_key(second["api_key"], store)) is not None
    assert hash_api_key(first["api_key"]) in store.saved


def test_revoking_twice_is_allowed(client: TestClient) -> None:
    key_id = client.post("/admin/keys", json=VALID_BODY).json()["key_id"]

    assert client.delete(f"/admin/keys/{key_id}").status_code == 204
    assert client.delete(f"/admin/keys/{key_id}").status_code == 204


def test_revoke_unknown_key_is_not_found(client: TestClient) -> None:
    response = client.delete("/admin/keys/k_999")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "key_not_found"


def test_revoke_without_admin_login_is_unauthorized(
    client: TestClient, store: FakeKeyStore
) -> None:
    key_id = client.post("/admin/keys", json=VALID_BODY).json()["key_id"]
    del app.dependency_overrides[require_admin]

    response = client.delete(f"/admin/keys/{key_id}")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    assert store.revoked == set()


def test_revoke_without_store_gives_503(client: TestClient) -> None:
    del app.dependency_overrides[get_key_store]

    response = client.delete("/admin/keys/k_1")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_configured"


def test_list_matches_spec_and_includes_revoked_keys(client: TestClient) -> None:
    use_usage({"k_1": Decimal("5.8")})
    first = client.post("/admin/keys", json=VALID_BODY).json()
    other = {k: v for k, v in VALID_BODY.items() if k != "max_tokens_limit"}
    second = client.post("/admin/keys", json=other | {"owner": "2팀"}).json()
    client.delete(f"/admin/keys/{second['key_id']}")

    response = client.get("/admin/keys")

    assert response.status_code == 200
    assert response.json() == {
        "keys": [
            {
                "key_id": "k_1",
                "owner": "1팀",
                "status": "active",
                "total_limit_usd": 10,
                "month_limit_usd": 3,
                "max_tokens_limit": 4096,
                "used_total_usd": 5.8,
            },
            {
                "key_id": "k_2",
                "owner": "2팀",
                "status": "revoked",
                "total_limit_usd": 10,
                "month_limit_usd": 3,
                "max_tokens_limit": None,
                "used_total_usd": 0,
            },
        ]
    }
    for issued in (first, second):
        assert issued["api_key"] not in response.text
        assert hash_api_key(issued["api_key"]) not in response.text


def test_list_without_keys_is_empty(client: TestClient) -> None:
    use_usage({})

    response = client.get("/admin/keys")

    assert response.status_code == 200
    assert response.json() == {"keys": []}


def test_list_without_admin_login_is_unauthorized(client: TestClient) -> None:
    use_usage({})
    del app.dependency_overrides[require_admin]

    response = client.get("/admin/keys")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_list_without_usage_gives_503_not_zero(client: TestClient) -> None:
    client.post("/admin/keys", json=VALID_BODY)

    response = client.get("/admin/keys")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_configured"
