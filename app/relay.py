"""POST /v1/chat/completions: 인증, 한도 확인, 회사 호출, 정산 순서로 처리한다."""

import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings, get_settings
from app.errors import ApiError
from app.keys import KeyStore, find_key, get_key_store
from app.providers.base import (
    InvalidProviderRequestError,
    Provider,
    ProviderAdapter,
    ProviderError,
    ProviderResult,
)
from app.providers.claude import create_claude_adapter
from app.providers.routing import UnsupportedModelError, select_adapter
from app.schemas import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    Choice,
    Usage,
)
from app.streaming import Settlement


@dataclass(frozen=True)
class VirtualKey:
    key_id: str
    allowed_models: tuple[str, ...]
    max_tokens_limit: int | None = None


class Billing(Protocol):
    async def settle(
        self, key: VirtualKey, model: str, result: ProviderResult
    ) -> Settlement: ...


def _invalid_key() -> ApiError:
    # 없는 키인지 회수된 키인지 구분해서 알려 주지 않는다.
    return ApiError(401, "invalid_key", "유효하지 않은 API 키입니다.")


# auto_error=False: FastAPI 기본 오류 대신 명세의 오류 형식을 쓴다.
_bearer = HTTPBearer(auto_error=False, description="발급받은 가상 키 (vk-...)")


async def _read_api_key(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if credentials is None:
        raise _invalid_key()
    return credentials.credentials


async def authenticate(
    # 키가 없는 요청은 저장소를 열기 전에 거부되도록 api_key를 먼저 둔다.
    api_key: Annotated[str, Depends(_read_api_key)],
    store: Annotated[KeyStore, Depends(get_key_store)],
) -> VirtualKey:
    # 회수가 바로 적용되도록 결과를 캐시하지 않고 요청마다 확인한다.
    record = await find_key(api_key, store)
    if record is None:
        raise _invalid_key()
    return VirtualKey(
        key_id=record.key_id,
        allowed_models=record.settings.allowed_models,
        max_tokens_limit=record.settings.max_tokens_limit,
    )


async def get_billing() -> Billing:
    # 비용 정산(#7, #8)이 이 함수를 대체한다. 기록할 수 없으면 회사 호출 전에 막아야
    # 비용이 기록되지 않은 채 쓰이는 일이 없다.
    raise ApiError(
        503, "not_ready", "정산 기능이 아직 준비되지 않아 요청을 처리할 수 없습니다."
    )


@lru_cache
def get_adapters() -> Mapping[Provider, ProviderAdapter]:
    return {Provider.CLAUDE: create_claude_adapter(get_settings())}


router = APIRouter()


@router.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(
    key: Annotated[VirtualKey, Depends(authenticate)],
    body: ChatRequest,
    billing: Annotated[Billing, Depends(get_billing)],
    adapters: Annotated[Mapping[Provider, ProviderAdapter], Depends(get_adapters)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    # 한도 차감(#8)과 회사 호출보다 먼저 확인해, 거부된 요청에 비용이 들지 않게 한다.
    if body.model not in key.allowed_models:
        raise ApiError(403, "model_not_allowed", "이 키로 사용할 수 없는 모델입니다.")

    if body.stream:
        raise ApiError(
            400, "invalid_request", "스트리밍 응답은 아직 지원하지 않습니다."
        )

    if (
        body.max_tokens is not None
        and body.max_completion_tokens is not None
        and body.max_tokens != body.max_completion_tokens
    ):
        raise ApiError(
            400,
            "invalid_request",
            "max_tokens와 max_completion_tokens 값이 서로 다릅니다. 하나만 지정해 주세요.",
        )

    limit = (
        key.max_tokens_limit
        if key.max_tokens_limit is not None
        else settings.default_max_tokens_limit
    )
    if body.max_completion_tokens is not None:
        field, requested = "max_completion_tokens", body.max_completion_tokens
    else:
        field, requested = "max_tokens", body.max_tokens

    if requested is None:
        final = limit
    elif requested > limit:
        raise ApiError(
            400, "invalid_request", f"{field}는 {limit} 이하로 지정해 주세요."
        )
    else:
        final = requested
    # 어댑터는 max_tokens만 보도록 한 필드로 합친다.
    request = body.model_copy(
        update={"max_tokens": final, "max_completion_tokens": None}
    )

    try:
        adapter = select_adapter(request.model, adapters)
        result = await adapter.chat(request)
    except UnsupportedModelError:
        raise ApiError(403, "model_not_allowed", "지원하지 않는 모델입니다.") from None
    except InvalidProviderRequestError as exc:
        raise ApiError(400, "invalid_request", str(exc)) from None
    except ProviderError:
        # 회사의 원본 오류에는 키 등 민감한 내용이 섞일 수 있어 메시지를 노출하지 않는다.
        raise ApiError(
            502,
            "provider_error",
            "AI 회사 호출에 실패했습니다. 잠시 후 다시 시도해 주세요.",
        ) from None

    settlement = await billing.settle(key, request.model, result)

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=request.model,
        choices=[
            Choice(
                message=AssistantMessage(content=result.content),
                finish_reason=result.finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=result.input_tokens,
            completion_tokens=result.output_tokens,
            total_tokens=result.input_tokens + result.output_tokens,
            cost_usd=settlement.cost_usd,
        ),
        remaining=settlement.remaining,
    )
