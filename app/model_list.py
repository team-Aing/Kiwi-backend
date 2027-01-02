"""GET /v1/models: 가상 키로 쓸 수 있는 모델 목록."""

from collections.abc import Mapping
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.providers.base import Provider, ProviderAdapter
from app.relay import VirtualKey, authenticate, get_adapters

# OpenAI 형식에 필요한 값이라 넣는다. 모델별 날짜를 관리하지 않으므로 명세의 값으로 고정한다.
MODEL_CREATED = 1798800000


class Model(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = MODEL_CREATED
    owned_by: Provider


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[Model]


router = APIRouter()


@router.get("/v1/models", response_model=ModelList)
async def list_models(
    key: Annotated[VirtualKey, Depends(authenticate)],
    adapters: Annotated[Mapping[Provider, ProviderAdapter], Depends(get_adapters)],
) -> ModelList:
    owners = {
        model: provider
        for provider, adapter in adapters.items()
        for model in adapter.models()
    }
    # 키에 허용되어 있어도 서버가 지원하지 않는 모델은 호출할 수 없으므로 뺀다.
    return ModelList(
        data=[
            Model(id=model, owned_by=owners[model])
            for model in key.allowed_models
            if model in owners
        ]
    )
