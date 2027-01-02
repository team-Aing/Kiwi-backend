"""가상 키 관리자 API."""

from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, Response
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from app.admin.auth import require_admin
from app.errors import ApiError
from app.keys import (
    KeySettings,
    KeyStatus,
    KeyStore,
    generate_api_key,
    get_key_store,
    hash_api_key,
)
from app.providers.routing import UnsupportedModelError, provider_for_model
from app.schemas import Usd


class KeyUsageReader(Protocol):
    async def total_used_by_key(self) -> Mapping[str, Decimal]:
        """key_id별 총 사용액. 기록이 없는 키는 빠져 있을 수 있다."""
        ...


# 사용 기록(#7)이 연결되면 바꾼다. 그전에 0을 보여 주면 안 쓴 키로 오해하므로 503을 낸다.
def get_key_usage_reader() -> KeyUsageReader:
    raise ApiError(503, "not_configured", "사용량 조회가 아직 연결되지 않았습니다.")


def _check_model(model: str) -> str:
    try:
        provider_for_model(model)
    except UnsupportedModelError:
        raise ValueError("지원하지 않는 모델") from None
    return model


Owner = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
LimitUsd = Annotated[Decimal, Field(gt=0, max_digits=12, decimal_places=2)]
ModelName = Annotated[str, AfterValidator(_check_model)]


class KeyCreate(BaseModel):
    # 필드 이름의 오타를 무시하면 관리자가 한도가 걸린 줄 알게 되므로 거부한다.
    model_config = ConfigDict(extra="forbid")

    owner: Owner
    total_limit_usd: LimitUsd
    month_limit_usd: LimitUsd
    allowed_models: list[ModelName] = Field(min_length=1)
    rate_limit_per_min: int = Field(gt=0)
    # 생략하면 서버 기본값을 쓴다.
    max_tokens_limit: int | None = Field(default=None, gt=0)

    @field_validator("month_limit_usd")
    @classmethod
    def _month_within_total(cls, value: Decimal, info: ValidationInfo) -> Decimal:
        total = info.data.get("total_limit_usd")
        if total is not None and value > total:
            raise ValueError("월 한도가 총 한도보다 큼")
        return value

    @field_validator("allowed_models")
    @classmethod
    def _remove_duplicates(cls, value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))


class KeyCreated(BaseModel):
    key_id: str
    api_key: str


class KeySummary(BaseModel):
    key_id: str
    owner: str
    status: KeyStatus
    total_limit_usd: Usd
    month_limit_usd: Usd
    max_tokens_limit: int | None  # null이면 서버 기본값을 쓰는 키다.
    used_total_usd: Usd


class KeyList(BaseModel):
    keys: list[KeySummary]


router = APIRouter(prefix="/admin/keys", dependencies=[Depends(require_admin)])


@router.post("", status_code=201, response_model=KeyCreated)
async def create_key(
    body: KeyCreate,
    response: Response,
    store: Annotated[KeyStore, Depends(get_key_store)],
) -> KeyCreated:
    api_key = generate_api_key()
    key_id = await store.create(
        hash_api_key(api_key),
        KeySettings(
            owner=body.owner,
            total_limit_usd=body.total_limit_usd,
            month_limit_usd=body.month_limit_usd,
            allowed_models=tuple(body.allowed_models),
            rate_limit_per_min=body.rate_limit_per_min,
            max_tokens_limit=body.max_tokens_limit,
        ),
    )
    # 키 원문이 브라우저나 프록시 캐시에 남지 않게 한다.
    response.headers["Cache-Control"] = "no-store"
    return KeyCreated(key_id=key_id, api_key=api_key)


@router.get("", response_model=KeyList)
async def list_keys(
    store: Annotated[KeyStore, Depends(get_key_store)],
    usage: Annotated[KeyUsageReader, Depends(get_key_usage_reader)],
) -> KeyList:
    records = await store.list_all()
    used = await usage.total_used_by_key()
    return KeyList(
        keys=[
            KeySummary(
                key_id=record.key_id,
                owner=record.settings.owner,
                status=record.status,
                total_limit_usd=record.settings.total_limit_usd,
                month_limit_usd=record.settings.month_limit_usd,
                max_tokens_limit=record.settings.max_tokens_limit,
                used_total_usd=used.get(record.key_id, Decimal(0)),
            )
            for record in records
        ]
    )


@router.delete("/{key_id}", status_code=204)
async def revoke_key(
    key_id: str, store: Annotated[KeyStore, Depends(get_key_store)]
) -> None:
    # 이미 회수된 키도 204로 답해, 같은 요청을 다시 보내도 안전하다.
    if not await store.revoke(key_id):
        raise ApiError(404, "key_not_found", "키를 찾을 수 없습니다.")
