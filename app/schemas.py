"""학생에게 공개하는 중계 API(POST /v1/chat/completions)의 요청·응답 형식.

학생이 OpenAI SDK를 그대로 쓸 수 있도록 OpenAI Chat Completions 형식을 따른다.
"""

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    model_serializer,
)

# 계산은 Decimal로 하고, 명세에 맞춰 JSON에는 숫자로 내보낸다.
Usd = Annotated[Decimal, PlainSerializer(float, return_type=float, when_used="json")]

FinishReason = Literal["stop", "length", "content_filter"]
ReasoningEffort = Literal["none", "low", "medium", "high"]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    # 생략하면 중계 로직이 키의 상한(없으면 서버 기본값)으로 채운다.
    max_tokens: int | None = Field(default=None, gt=0)
    # OpenAI의 새 이름. max_tokens와 같은 뜻이며 중계 로직이 max_tokens로 합친다.
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stream: bool = False
    # OpenAI 형식의 생각하기 강도. 생략하면 비용이 가장 적은 설정을 쓴다.
    # 생각에 쓴 토큰도 출력 토큰으로 청구되고 max_tokens에 포함된다.
    reasoning_effort: ReasoningEffort | None = None


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: FinishReason


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # OpenAI 형식에 없는 추가 필드
    cost_usd: Usd


class Remaining(BaseModel):
    total_usd: Usd
    month_usd: Usd


class ChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int  # 유닉스 시각(초)
    model: str
    choices: list[Choice]
    usage: Usage
    # OpenAI 형식에 없는 추가 필드
    remaining: Remaining


class ChunkDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: ChunkDelta
    finish_reason: FinishReason | None

    @model_serializer(mode="wrap")
    def _keep_finish_reason(self, handler: SerializerFunctionWrapHandler) -> Any:
        # exclude_none으로 내보내도 finish_reason은 null로 남긴다(OpenAI와 같다).
        data = handler(self)
        data.setdefault("finish_reason", None)
        return data


class ChatChunk(BaseModel):
    """스트리밍 응답의 한 조각. 직렬화할 때는 exclude_none=True로 쓴다."""

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    # 마지막 조각에만 붙는다.
    usage: Usage | None = None
    remaining: Remaining | None = None
