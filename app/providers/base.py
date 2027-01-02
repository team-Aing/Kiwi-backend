"""AI 회사별 어댑터가 지켜야 하는 공통 규칙.

어댑터는 형식 변환과 회사 API 호출만 맡는다.
키 인증, 한도, 비용 계산은 중계 로직이 맡으므로 어댑터에 넣지 않는다.
"""

from collections.abc import AsyncGenerator, Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from app.schemas import ChatRequest, FinishReason


class Provider(StrEnum):
    CLAUDE = "claude"
    OPENAI = "openai"
    GEMINI = "gemini"


@dataclass(frozen=True)
class ProviderResult:
    """회사마다 다른 응답을 통일한 결과. 토큰 수는 비용 정산에 쓴다."""

    content: str
    input_tokens: int
    output_tokens: int
    finish_reason: FinishReason


@dataclass(frozen=True)
class TextDelta:
    """스트림에서 받은 글자 조각."""

    text: str


@dataclass(frozen=True)
class StreamEnd:
    """스트림의 마지막 이벤트. 실제 토큰 수와 종료 이유를 담는다."""

    input_tokens: int
    output_tokens: int
    finish_reason: FinishReason


StreamEvent = TextDelta | StreamEnd


class ProviderError(Exception):
    """회사 API 오류나 시간 초과. 중계 로직이 502 provider_error로 바꾼다.

    메시지에 진짜 API 키나 회사의 원본 응답을 넣지 않는다.
    """

    def __init__(self, provider: Provider, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider


class InvalidProviderRequestError(Exception):
    """이 모델이 처리할 수 없는 요청. 중계 로직이 400 invalid_request로 바꾼다.

    메시지는 학생에게 그대로 보이므로 요청 내용이나 키를 넣지 않는다.
    """


class ProviderAdapter(Protocol):
    def models(self) -> Collection[str]:
        """학생이 쓸 수 있는 모델 이름. chat()이 받는 이름과 같아야 한다."""
        ...

    async def chat(self, request: ChatRequest) -> ProviderResult:
        """회사 API를 호출한다. 실패하면 ProviderError를 발생시킨다.

        호출 전에 잘못된 요청임을 알면 InvalidProviderRequestError,
        모르는 모델 이름이면 UnsupportedModelError를 발생시킨다.

        max_tokens는 중계 로직이 채운 뒤 넘기므로 None이 아니다.
        """
        ...

    def stream(self, request: ChatRequest) -> AsyncGenerator[StreamEvent, None]:
        """회사 스트림을 이벤트로 바꿔 내보낸다.

        StreamEnd는 정확히 한 번, 마지막에만 나온다.
        실패하면 ProviderError를 발생시킨다.
        중계 로직이 aclose()로 닫으므로 async 제너레이터로 구현한다.
        """
        ...
