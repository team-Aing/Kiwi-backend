from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.admin.auth import require_admin
from app.admin.credits import get_credit_store, get_usage_reader
from app.main import app
from app.providers.base import Provider

UNAUTHORIZED = {
    "error": {
        "message": "관리자 로그인이 필요합니다.",
        "type": "unauthorized",
        "param": None,
        "code": "unauthorized",
    }
}


class FakeCreditStore:
    def __init__(self) -> None:
        self.charges: list[tuple[Provider, Decimal]] = []

    async def add_charge(self, provider: Provider, amount_usd: Decimal) -> None:
        self.charges.append((provider, amount_usd))

    async def total_charged(self) -> dict[Provider, Decimal]:
        totals: dict[Provider, Decimal] = {}
        for provider, amount in self.charges:
            totals[provider] = totals.get(provider, Decimal(0)) + amount
        return totals


class FakeUsageReader:
    def __init__(self, used: dict[Provider, Decimal] | None = None) -> None:
        self.used = used or {}

    async def total_used(self) -> dict[Provider, Decimal]:
        return self.used


@pytest.fixture
def client() -> Iterator[TestClient]:
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def use_fakes(store: FakeCreditStore, reader: FakeUsageReader) -> None:
    app.dependency_overrides[get_credit_store] = lambda: store
    app.dependency_overrides[get_usage_reader] = lambda: reader


def use_admin() -> None:
    app.dependency_overrides[require_admin] = lambda: None


def assert_unauthorized(response: Any) -> None:
    assert response.status_code == 401
    body = response.json()
    assert body == UNAUTHORIZED
    assert "detail" not in body


def test_get_without_token_is_unauthorized(client: TestClient) -> None:
    assert_unauthorized(client.get("/admin/providers/credits"))


def test_post_without_token_is_unauthorized(client: TestClient) -> None:
    response = client.post("/admin/providers/claude/credits", json={"amount_usd": 50})

    assert_unauthorized(response)


def test_arbitrary_bearer_token_is_unauthorized(client: TestClient) -> None:
    headers = {"Authorization": "Bearer arbitrary-token"}

    assert_unauthorized(client.get("/admin/providers/credits", headers=headers))
    assert_unauthorized(
        client.post(
            "/admin/providers/claude/credits",
            json={"amount_usd": 50},
            headers=headers,
        )
    )


def test_post_is_unauthorized_before_store_and_saves_nothing(
    client: TestClient,
) -> None:
    store = FakeCreditStore()
    use_fakes(store, FakeUsageReader())

    response = client.post("/admin/providers/claude/credits", json={"amount_usd": 50})

    assert_unauthorized(response)
    assert store.charges == []


def test_stores_not_connected_gives_503_not_zero(client: TestClient) -> None:
    use_admin()

    get_response = client.get("/admin/providers/credits")
    post_response = client.post(
        "/admin/providers/claude/credits", json={"amount_usd": 50}
    )

    for response in (get_response, post_response):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "not_configured"
        assert "providers" not in response.json()


def test_get_returns_each_provider_without_mixing_amounts(client: TestClient) -> None:
    use_admin()
    store = FakeCreditStore()
    store.charges = [
        (Provider.CLAUDE, Decimal(100)),
        (Provider.OPENAI, Decimal("50.5")),
        (Provider.GEMINI, Decimal(20)),
    ]
    use_fakes(
        store,
        FakeUsageReader(
            {
                Provider.CLAUDE: Decimal("12.5"),
                Provider.OPENAI: Decimal("0.25"),
                Provider.GEMINI: Decimal(20),
            }
        ),
    )

    response = client.get("/admin/providers/credits")

    assert response.status_code == 200
    assert response.json() == {
        "providers": [
            {"name": "claude", "used_usd": 12.5, "remaining_usd": 87.5},
            {"name": "openai", "used_usd": 0.25, "remaining_usd": 50.25},
            {"name": "gemini", "used_usd": 20.0, "remaining_usd": 0.0},
        ]
    }


def test_several_charges_add_up_in_get(client: TestClient) -> None:
    use_admin()
    store = FakeCreditStore()
    use_fakes(store, FakeUsageReader())

    first = client.post("/admin/providers/claude/credits", json={"amount_usd": 50})
    second = client.post("/admin/providers/claude/credits", json={"amount_usd": 30.5})

    assert first.status_code == 201
    assert first.json() == {"name": "claude", "amount_usd": 50.0}
    assert second.status_code == 201
    assert second.json() == {"name": "claude", "amount_usd": 30.5}

    claude = client.get("/admin/providers/credits").json()["providers"][0]
    assert claude == {"name": "claude", "used_usd": 0.0, "remaining_usd": 80.5}


def test_provider_without_records_is_zero(client: TestClient) -> None:
    use_admin()
    use_fakes(FakeCreditStore(), FakeUsageReader())

    response = client.get("/admin/providers/credits")

    assert response.json()["providers"] == [
        {"name": "claude", "used_usd": 0.0, "remaining_usd": 0.0},
        {"name": "openai", "used_usd": 0.0, "remaining_usd": 0.0},
        {"name": "gemini", "used_usd": 0.0, "remaining_usd": 0.0},
    ]


def test_negative_remaining_is_preserved(client: TestClient) -> None:
    use_admin()
    use_fakes(
        FakeCreditStore(),
        FakeUsageReader({Provider.CLAUDE: Decimal("12.5")}),
    )

    response = client.get("/admin/providers/credits")

    claude = response.json()["providers"][0]
    assert claude == {"name": "claude", "used_usd": 12.5, "remaining_usd": -12.5}


def assert_invalid_request(response: Any) -> None:
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "invalid_request"
    assert "detail" not in body


@pytest.mark.parametrize("amount", [0, -1, 1.005])
def test_invalid_amount_is_rejected_and_not_saved(
    client: TestClient, amount: float
) -> None:
    use_admin()
    store = FakeCreditStore()
    use_fakes(store, FakeUsageReader())

    response = client.post(
        "/admin/providers/claude/credits", json={"amount_usd": amount}
    )

    assert_invalid_request(response)
    assert store.charges == []


def test_unknown_provider_is_rejected_and_not_saved(client: TestClient) -> None:
    use_admin()
    store = FakeCreditStore()
    use_fakes(store, FakeUsageReader())

    response = client.post("/admin/providers/unknown/credits", json={"amount_usd": 50})

    assert_invalid_request(response)
    assert store.charges == []


def test_missing_body_is_rejected_and_not_saved(client: TestClient) -> None:
    use_admin()
    store = FakeCreditStore()
    use_fakes(store, FakeUsageReader())

    response = client.post("/admin/providers/claude/credits")

    assert_invalid_request(response)
    assert store.charges == []
