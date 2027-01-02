from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.providers.base import Provider
from app.providers.claude import create_claude_adapter
from app.relay import VirtualKey, authenticate, get_adapters


@pytest.fixture
def client() -> Iterator[TestClient]:
    # 목록 조회는 회사 API를 호출하지 않으므로 진짜 키 없이 실제 어댑터를 쓴다.
    adapter = create_claude_adapter(Settings(_env_file=None))
    app.dependency_overrides[get_adapters] = lambda: {Provider.CLAUDE: adapter}
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def get_models(client: TestClient, *allowed: str) -> Any:
    key = VirtualKey(key_id="k_1", allowed_models=allowed)
    app.dependency_overrides[authenticate] = lambda: key
    return client.get("/v1/models")


def test_response_matches_spec(client: TestClient) -> None:
    response = get_models(client, "claude-haiku")

    assert response.status_code == 200
    assert response.json() == {
        "object": "list",
        "data": [
            {
                "id": "claude-haiku",
                "object": "model",
                "created": 1798800000,
                "owned_by": "claude",
            }
        ],
    }


@pytest.mark.parametrize(
    ("allowed", "expected"),
    [
        (["claude-sonnet", "claude-haiku"], ["claude-sonnet", "claude-haiku"]),
        (["claude-sonnet"], ["claude-sonnet"]),
        (["gpt-test", "claude-haikuu", "claude-haiku"], ["claude-haiku"]),
        (["gpt-test"], []),
    ],
    ids=["all", "only-allowed", "skips-unsupported", "none-usable"],
)
def test_lists_only_usable_models(
    client: TestClient, allowed: list[str], expected: list[str]
) -> None:
    response = get_models(client, *allowed)

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == expected


def test_without_key_is_unauthorized(client: TestClient) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_key"
