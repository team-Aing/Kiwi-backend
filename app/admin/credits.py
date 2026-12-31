"""회사별 크레딧 상태와 충전 관리자 API.

잔액 = 총 충전액 - 총 사용액. 저장소(#3/#7)와 관리자 인증(#13)은 아직 없으므로
인터페이스 뒤에 두고, 연결되기 전에는 503 또는 401로 닫아 둔다.
"""

from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.admin.auth import require_admin
from app.errors import ApiError
from app.providers.base import Provider
from app.schemas import Usd


class CreditStore(Protocol):
    async def add_charge(self, provider: Provider, amount_usd: Decimal) -> None: ...

    async def total_charged(self) -> Mapping[Provider, Decimal]:
        """기록이 없는 회사는 키가 없을 수 있다."""
        ...


class UsageReader(Protocol):
    async def total_used(self) -> Mapping[Provider, Decimal]:
        """기록이 없는 회사는 키가 없을 수 있다."""
        ...


# 0을 돌려주면 잘못된 잔액이 보이므로, 연결 전에는 값 대신 503을 낸다.
def get_credit_store() -> CreditStore:
    raise ApiError(503, "not_configured", "크레딧 저장소가 아직 연결되지 않았습니다.")


def get_usage_reader() -> UsageReader:
    raise ApiError(503, "not_configured", "사용량 조회가 아직 연결되지 않았습니다.")


class ProviderCredit(BaseModel):
    name: Provider
    used_usd: Usd
    remaining_usd: Usd


class CreditsResponse(BaseModel):
    providers: list[ProviderCredit]


class CreditCharge(BaseModel):
    amount_usd: Decimal = Field(gt=0, max_digits=12, decimal_places=2)


class ChargeResponse(BaseModel):
    name: Provider
    amount_usd: Usd


router = APIRouter(prefix="/admin/providers", dependencies=[Depends(require_admin)])


@router.get("/credits", response_model=CreditsResponse)
async def get_credits(
    store: Annotated[CreditStore, Depends(get_credit_store)],
    reader: Annotated[UsageReader, Depends(get_usage_reader)],
) -> CreditsResponse:
    charged = await store.total_charged()
    used = await reader.total_used()

    # 응답은 항상 Provider 순서의 전체 목록이다. 음수 잔액은 충전 누락을 드러내므로 보정하지 않는다.
    providers = []
    for provider in Provider:
        used_usd = used.get(provider, Decimal(0))
        remaining_usd = charged.get(provider, Decimal(0)) - used_usd
        providers.append(
            ProviderCredit(
                name=provider, used_usd=used_usd, remaining_usd=remaining_usd
            )
        )
    return CreditsResponse(providers=providers)


@router.post("/{provider}/credits", status_code=201, response_model=ChargeResponse)
async def add_credit(
    provider: Provider,
    body: CreditCharge,
    store: Annotated[CreditStore, Depends(get_credit_store)],
) -> ChargeResponse:
    await store.add_charge(provider, body.amount_usd)
    return ChargeResponse(name=provider, amount_usd=body.amount_usd)
