"""스트리밍 중계: 회사 스트림을 학생에게 SSE로 보내고, 끝나면 정산한다.

회사 스트림 읽기와 정산은 별도 태스크가 맡는다.
학생 연결이 끊겨도 태스크는 취소되지 않고 끝까지 읽어 정산한다.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from decimal import Decimal

from fastapi.responses import StreamingResponse

from app.providers.base import (
    Provider,
    ProviderAdapter,
    ProviderError,
    StreamEnd,
)
from app.providers.routing import provider_for_model
from app.schemas import (
    ChatChunk,
    ChatRequest,
    ChunkChoice,
    ChunkDelta,
    FinishReason,
    Remaining,
    Usage,
)

logger = logging.getLogger(__name__)

SSE_HEADERS = {"Cache-Control": "no-cache"}
PROVIDER_ERROR_MESSAGE = "AI 회사 응답 중 오류가 나서 응답을 끝냅니다."
INTERNAL_ERROR_MESSAGE = "서버 내부 오류로 응답을 끝냅니다."


@dataclass(frozen=True)
class StreamOutcome:
    """정산에 넘기는 스트림 결과.

    end가 있으면 실제 토큰 수를 안다.
    end가 None이고 started가 False면 첫 이벤트 전에 실패해 예약을 되돌릴 수 있다.
    end가 None이고 started가 True면 중간에 실패해 토큰 수를 모른다. 0으로 추정하지 않는다.
    """

    end: StreamEnd | None
    started: bool


@dataclass(frozen=True)
class Settlement:
    """정산 결과. 마지막 조각에 실어 학생에게 보낸다."""

    cost_usd: Decimal
    remaining: Remaining


# 스트림이 끝나면 정확히 한 번 호출된다. 학생 요청이 끝난 뒤에 실행될 수 있으므로
# 요청 범위의 DB 세션을 쓰면 안 된다.
Settle = Callable[[StreamOutcome], Awaitable[Settlement]]


def _chunk_line(
    chat_id: str,
    created: int,
    model: str,
    delta: ChunkDelta,
    finish_reason: FinishReason | None = None,
    usage: Usage | None = None,
    remaining: Remaining | None = None,
) -> str:
    chunk = ChatChunk(
        id=chat_id,
        created=created,
        model=model,
        choices=[ChunkChoice(delta=delta, finish_reason=finish_reason)],
        usage=usage,
        remaining=remaining,
    )
    return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"


def _error_line(code: str, message: str) -> str:
    body = {"error": {"code": code, "message": message}}
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


async def _read_queue(queue: asyncio.Queue[str | None]) -> AsyncIterator[str]:
    # 이 제너레이터는 연결이 끊기면 취소된다. 정산이나 회사 읽기는 여기서 하지 않는다.
    while (line := await queue.get()) is not None:
        yield line


class StreamRelay:
    def __init__(self, time_limit: float = 600) -> None:
        self._time_limit = time_limit  # 회사 스트림 읽기의 전체 제한 시간(초)
        # 실행 중인 태스크를 강하게 참조해 GC로 사라지지 않게 한다.
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(
        self, request: ChatRequest, adapter: ProviderAdapter, settle: Settle
    ) -> StreamingResponse:
        """첫 이벤트를 받은 뒤 응답을 돌려준다.

        첫 이벤트 전에 실패하면 ProviderError를 발생시킨다(라우트에서 502로 바꾼다).
        """
        provider = provider_for_model(request.model)
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        first: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            self._run(request, adapter, settle, provider, queue, first)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        # shield: start()가 취소되어도 first는 건드리지 않아, 태스크가 정산을 끝낼 수 있다.
        await asyncio.shield(first)
        return StreamingResponse(
            _read_queue(queue), media_type="text/event-stream", headers=SSE_HEADERS
        )

    async def drain(self) -> None:
        """실행 중인 모든 태스크가 끝날 때까지 기다린다(서버 종료용)."""
        while self._tasks:
            await asyncio.wait(list(self._tasks))

    async def _run(
        self,
        request: ChatRequest,
        adapter: ProviderAdapter,
        settle: Settle,
        provider: Provider,
        queue: asyncio.Queue[str | None],
        first: asyncio.Future[None],
    ) -> None:
        chat_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        started = False
        end: StreamEnd | None = None
        try:
            try:
                async with aclosing(adapter.stream(request)) as events:
                    async with asyncio.timeout(self._time_limit):
                        async for event in events:
                            if not started:
                                started = True
                                queue.put_nowait(
                                    _chunk_line(
                                        chat_id,
                                        created,
                                        request.model,
                                        ChunkDelta(role="assistant"),
                                    )
                                )
                                _resolve(first)
                            # StreamEnd 뒤에도 제너레이터를 끝까지 돌려, 어댑터가 정상 종료하게 한다.
                            if isinstance(event, StreamEnd):
                                end = event
                            else:
                                queue.put_nowait(
                                    _chunk_line(
                                        chat_id,
                                        created,
                                        request.model,
                                        ChunkDelta(content=event.text),
                                    )
                                )
                if end is None:
                    logger.warning("StreamEnd 없이 스트림이 끝남")
            except Exception as exc:  # noqa: BLE001 - 어떤 실패든 학생에게 끝을 알려야 한다
                # 예외 메시지에는 진짜 API 키가 섞일 수 있어 타입 이름만 남긴다.
                logger.warning("스트림 읽기 실패: %s", type(exc).__name__)

            outcome = StreamOutcome(end=end, started=started)
            settlement: Settlement | None = None
            try:
                settlement = await settle(outcome)
            except Exception as exc:  # noqa: BLE001 - 어떤 실패든 학생에게 끝을 알려야 한다
                logger.error("정산 실패: %s", type(exc).__name__)

            # 정산이 끝난 뒤에 실패를 알려야 start()가 502를 돌려줄 때 예약이 이미 되돌려진다.
            if not started:
                _reject(first, ProviderError(provider, "스트림 시작 전 실패"))
            elif settlement is None:
                queue.put_nowait(_error_line("internal_error", INTERNAL_ERROR_MESSAGE))
            elif end is None:
                queue.put_nowait(_error_line("provider_error", PROVIDER_ERROR_MESSAGE))
            else:
                usage = Usage(
                    prompt_tokens=end.input_tokens,
                    completion_tokens=end.output_tokens,
                    total_tokens=end.input_tokens + end.output_tokens,
                    cost_usd=settlement.cost_usd,
                )
                queue.put_nowait(
                    _chunk_line(
                        chat_id,
                        created,
                        request.model,
                        ChunkDelta(),
                        finish_reason=end.finish_reason,
                        usage=usage,
                        remaining=settlement.remaining,
                    )
                )
                queue.put_nowait("data: [DONE]\n\n")
        finally:
            # 어떤 경로로 끝나도 start()가 기다리지 않고, 응답 큐도 반드시 닫힌다.
            _reject(first, ProviderError(provider, "스트림 작업이 중단됨"))
            queue.put_nowait(None)


def _resolve(first: asyncio.Future[None]) -> None:
    if not first.done():
        first.set_result(None)


def _reject(first: asyncio.Future[None], error: ProviderError) -> None:
    if not first.done():
        first.set_exception(error)
