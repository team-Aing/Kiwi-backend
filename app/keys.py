"""가상 키의 생성, 해시, 확인.

키 원문은 발급 응답에서 한 번만 보여 준다. 저장소에는 해시만 넘긴다.
"""

import hashlib
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Protocol

from app.errors import ApiError

KEY_PREFIX = "vk-"

KeyStatus = Literal["active", "revoked"]


@dataclass(frozen=True)
class KeySettings:
    owner: str
    total_limit_usd: Decimal
    month_limit_usd: Decimal
    allowed_models: tuple[str, ...]
    rate_limit_per_min: int
    max_tokens_limit: int | None = None  # None이면 서버 기본값을 쓴다.


@dataclass(frozen=True)
class KeyRecord:
    key_id: str
    settings: KeySettings
    status: KeyStatus = "active"


class KeyStore(Protocol):
    async def create(self, key_hash: str, settings: KeySettings) -> str:
        """키를 저장하고 새 key_id를 돌려준다."""
        ...

    async def find_active(self, key_hash: str) -> KeyRecord | None:
        """해시가 일치하는 키를 찾는다. 회수된 키는 돌려주지 않는다."""
        ...

    async def list_all(self) -> Sequence[KeyRecord]:
        """회수된 키를 포함한 모든 키를 발급 순서대로 돌려준다."""
        ...

    async def revoke(self, key_id: str) -> bool:
        """키를 회수 상태로 바꾼다. 없는 키면 False, 이미 회수된 키면 True를 돌려준다.

        사용 기록이 남아야 하므로 행을 지우지 않는다.
        """
        ...


# DB(#3)가 정해지면 이 함수가 실제 저장소를 돌려주도록 바꾼다.
def get_key_store() -> KeyStore:
    raise ApiError(503, "not_configured", "키 저장소가 아직 연결되지 않았습니다.")


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(api_key: str) -> str:
    # 키가 256비트 난수라 추측할 수 없으므로, 비밀번호와 달리 느린 해시나 솔트가 필요 없다.
    # 같은 키는 항상 같은 해시가 되어 DB에서 바로 찾을 수 있다.
    return hashlib.sha256(api_key.encode()).hexdigest()


async def find_key(api_key: str, store: KeyStore) -> KeyRecord | None:
    """유효한 키면 정보를, 없거나 회수된 키면 None을 돌려준다."""
    if not api_key.startswith(KEY_PREFIX):
        return None
    return await store.find_active(hash_api_key(api_key))
