"""Claude 어댑터. 중계 요청을 Anthropic Messages API 형식으로 바꾼다."""

import logging
from collections.abc import Collection

import anthropic
from anthropic import Omit, omit
from anthropic.types import (
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlock,
    ThinkingConfigParam,
)

from app.config import Settings
from app.providers.base import (
    InvalidProviderRequestError,
    Provider,
    ProviderError,
    ProviderResult,
)
from app.providers.routing import UnsupportedModelError
from app.schemas import ChatRequest, FinishReason, ReasoningEffort

logger = logging.getLogger(__name__)

MODEL_ALIASES = {
    "claude-haiku": "claude-haiku-5-5",
    "claude-sonnet": "claude-sonnet-5-6",
}

FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


class ClaudeAdapter:
    def __init__(self, client: anthropic.AsyncAnthropic) -> None:
        self._client = client

    def models(self) -> Collection[str]:
        return MODEL_ALIASES.keys()

    async def chat(self, request: ChatRequest) -> ProviderResult:
        alias = request.model
        if alias not in MODEL_ALIASES:
            raise UnsupportedModelError(alias)

        system, messages = _convert_messages(request)
        thinking, output_config = _effort_params(alias, request.reasoning_effort)

        try:
            response = await self._client.messages.create(
                model=MODEL_ALIASES[alias],
                max_tokens=request.max_tokens,
                system=system,
                messages=messages,
                thinking=thinking,
                output_config=output_config,
            )
        except anthropic.APITimeoutError as exc:
            logger.warning("Claude 호출 실패: %s", type(exc).__name__)
            raise ProviderError(Provider.CLAUDE, "응답 시간 초과") from None
        except anthropic.APIStatusError as exc:
            logger.warning(
                "Claude 호출 실패: %s status_code=%s request_id=%s",
                type(exc).__name__,
                exc.status_code,
                exc.request_id,
            )
            raise ProviderError(Provider.CLAUDE, "API 오류") from None
        except (anthropic.APIError, ValueError) as exc:
            # 응답 JSON 파싱 실패는 SDK가 ValueError로 올리므로 여기서 함께 잡는다.
            logger.warning("Claude 호출 실패: %s", type(exc).__name__)
            raise ProviderError(Provider.CLAUDE, "연결 오류") from None

        if not isinstance(response, Message):
            logger.warning("Claude 응답 형식 오류: %s", type(response).__name__)
            raise ProviderError(Provider.CLAUDE, "연결 오류")

        finish_reason = FINISH_REASONS.get(response.stop_reason or "")
        if finish_reason is None:
            # 토큰은 이미 과금되었으므로 오류로 끊지 않고 정산까지 보낸다.
            logger.warning("Claude 알 수 없는 종료 사유: %r", response.stop_reason)
            finish_reason = "stop"

        content = "".join(
            block.text for block in response.content if isinstance(block, TextBlock)
        )
        # 본문이 비어 있어도 토큰은 과금되므로 오류로 바꾸지 않고 정산되게 한다.
        return ProviderResult(
            content=content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            finish_reason=finish_reason,
        )


def _convert_messages(request: ChatRequest) -> tuple[str | Omit, list[MessageParam]]:
    for message in request.messages:
        if not message.content.strip():
            raise InvalidProviderRequestError("빈 메시지는 보낼 수 없습니다.")

    system_parts = [m.content for m in request.messages if m.role == "system"]
    messages: list[MessageParam] = [
        {"role": m.role, "content": m.content}
        for m in request.messages
        if m.role != "system"
    ]

    if not messages:
        raise InvalidProviderRequestError("user 메시지가 없습니다.")
    if messages[0]["role"] != "user":
        raise InvalidProviderRequestError("첫 메시지는 user여야 합니다.")
    # 마지막 assistant 메시지(prefill)는 이 모델들이 거부한다.
    if messages[-1]["role"] != "user":
        raise InvalidProviderRequestError("마지막 메시지는 user여야 합니다.")

    system = "\n\n".join(system_parts) if system_parts else omit
    return system, messages


def _effort_params(
    alias: str, effort: ReasoningEffort | None
) -> tuple[ThinkingConfigParam | Omit, OutputConfigParam | Omit]:
    if alias == "claude-haiku":
        # Haiku는 생각하기를 끌 수 있어서 None이나 none이면 끈다.
        if effort in (None, "none"):
            return {"type": "disabled"}, omit
        return {"type": "adaptive"}, {"effort": effort}

    # Sonnet은 생각하기를 끌 수 없어서 thinking을 보내지 않고 effort로만 조절한다.
    if effort == "none":
        raise InvalidProviderRequestError(
            "claude-sonnet은 생각하기를 끌 수 없습니다. reasoning_effort를 low 이상으로 지정하세요."
        )
    return omit, {"effort": effort or "low"}


def create_claude_adapter(settings: Settings) -> ClaudeAdapter:
    client = anthropic.AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value(),
        timeout=settings.provider_timeout_seconds,
        # 시간 초과된 요청도 과금될 수 있어서 SDK가 재시도하면 두 번 과금될 수 있다.
        # 재시도는 호출하는 쪽 OpenAI SDK가 맡는다.
        max_retries=0,
    )
    return ClaudeAdapter(client)
