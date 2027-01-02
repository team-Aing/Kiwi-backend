"""가상 키 관리자 API."""

from decimal import Decimal
from typing import Annotated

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
    KeyStore,
    generate_api_key,
    get_key_store,
    hash_api_key,
)
from app.providers.routing import UnsupportedModelError, provider_for_model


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


@router.delete("/{key_id}", status_code=204)
async def revoke_key(
    key_id: str, store: Annotated[KeyStore, Depends(get_key_store)]
) -> None:
    # 이미 회수된 키도 204로 답해, 같은 요청을 다시 보내도 안전하다.
    if not await store.revoke(key_id):
        raise ApiError(404, "key_not_found", "키를 찾을 수 없습니다.")
