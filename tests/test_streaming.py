import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable
from decimal import Decimal
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from app.providers.base import (
    Provider,
    ProviderError,
    StreamEnd,
    StreamEvent,
    TextDelta,
)
from app.schemas import ChatRequest, Remaining
from app.streaming import (
    INTERNAL_ERROR_MESSAGE,
    PROVIDER_ERROR_MESSAGE,
    Settle,
    Settlement,
    StreamOutcome,
    StreamRelay,
)

COST = Decimal("0.0001")
REMAINING = Remaining(total_usd=Decimal("4.20"), month_usd=Decimal("1.10"))
SECRET = "sk-fake-secret-123"


def make_request() -> ChatRequest:
    return ChatRequest(
        model="claude-haiku",
        messages=[{"role": "user", "content": "안녕"}],
        stream=True,
    )


def make_settle(
    outcomes: list[StreamOutcome], error: Exception | None = None
) -> Settle:
    async def settle(outcome: StreamOutcome) -> Settlement:
        await asyncio.sleep(0.01)  # 실제로 기다린 뒤에 기록한다
        outcomes.append(outcome)
        if error is not None:
            raise error
        return Settlement(cost_usd=COST, remaining=REMAINING)

    return settle


class ScriptedAdapter:
    """events를 차례로 내보낸 뒤, error가 있으면 던진다."""

    def __init__(
        self, events: list[StreamEvent], error: Exception | None = None
    ) -> None:
        self.events = events
        self.error = error
        self.finished = False

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error
        self.finished = True


class HangingAdapter:
    """첫 조각 뒤 영원히 오지 않는 이벤트를 기다린다."""

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        yield TextDelta("안녕")
        await asyncio.Event().wait()


def run(coro: Awaitable[Any]) -> Any:
    # 어떤 경로에서도 테스트가 멈추지 않도록 전체 시간을 제한한다.
    return asyncio.run(asyncio.wait_for(coro, 10))


async def read_body(response: StreamingResponse) -> list[str]:
    return [chunk async for chunk in response.body_iterator]


def events_of(chunks: list[str]) -> list[str]:
    return [c.removeprefix("data: ").removesuffix("\n\n") for c in chunks]


def payloads_of(chunks: list[str]) -> list[dict[str, Any]]:
    return [json.loads(e) for e in events_of(chunks) if e != "[DONE]"]


def delta_choice(content: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"index": 0, **content}]


def test_normal_stream_matches_wire_format() -> None:
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter(
        [TextDelta("안녕"), TextDelta("하세요"), StreamEnd(10, 12, "stop")]
    )

    async def main() -> list[str]:
        relay = StreamRelay()
        response = await relay.start(make_request(), adapter, make_settle(outcomes))
        chunks = []
        async for chunk in response.body_iterator:
            if '"finish_reason":"stop"' in chunk:
                # 마지막 조각을 보내기 전에 정산이 끝나 있어야 한다.
                assert len(outcomes) == 1
            chunks.append(chunk)
        await relay.drain()
        return chunks

    chunks = run(main())

    assert events_of(chunks)[-1] == "[DONE]"
    raw = "".join(chunks)
    assert '"content":"안녕"' in raw  # 한글이 이스케이프 없이 나간다
    assert '"content":"하세요"' in raw
    payloads = payloads_of(chunks)
    for payload in payloads:
        assert payload.pop("id").startswith("chatcmpl-")
        assert isinstance(payload.pop("created"), int)
    assert payloads == [
        {
            "object": "chat.completion.chunk",
            "model": "claude-haiku",
            "choices": delta_choice(
                {"delta": {"role": "assistant"}, "finish_reason": None}
            ),
        },
        {
            "object": "chat.completion.chunk",
            "model": "claude-haiku",
            "choices": delta_choice(
                {"delta": {"content": "안녕"}, "finish_reason": None}
            ),
        },
        {
            "object": "chat.completion.chunk",
            "model": "claude-haiku",
            "choices": delta_choice(
                {"delta": {"content": "하세요"}, "finish_reason": None}
            ),
        },
        {
            "object": "chat.completion.chunk",
            "model": "claude-haiku",
            "choices": delta_choice({"delta": {}, "finish_reason": "stop"}),
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 12,
                "total_tokens": 22,
                "cost_usd": 0.0001,
            },
            "remaining": {"total_usd": 4.2, "month_usd": 1.1},
        },
    ]
    assert outcomes == [StreamOutcome(end=StreamEnd(10, 12, "stop"), started=True)]


def test_failure_before_first_event_raises_and_settles_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter([], error=ProviderError(Provider.CLAUDE, SECRET))

    async def main() -> None:
        relay = StreamRelay()
        with pytest.raises(ProviderError) as excinfo:
            await relay.start(make_request(), adapter, make_settle(outcomes))
        # 502로 응답하기 전에 정산이 끝나 있어야 한다.
        assert len(outcomes) == 1
        assert SECRET not in str(excinfo.value)
        await relay.drain()

    run(main())

    assert outcomes == [StreamOutcome(end=None, started=False)]
    assert SECRET not in caplog.text


def test_settle_error_after_midway_failure_sends_internal_error() -> None:
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter(
        [TextDelta("안녕")], error=ProviderError(Provider.CLAUDE, SECRET)
    )

    async def main() -> list[str]:
        relay = StreamRelay()
        settle = make_settle(outcomes, error=RuntimeError(SECRET))
        response = await relay.start(make_request(), adapter, settle)
        chunks = await read_body(response)
        await relay.drain()
        return chunks

    chunks = run(main())
    body = "".join(chunks)

    assert events_of(chunks)[-1] == json.dumps(
        {"error": {"code": "internal_error", "message": INTERNAL_ERROR_MESSAGE}},
        ensure_ascii=False,
    )
    assert "[DONE]" not in body
    assert SECRET not in body
    assert outcomes == [StreamOutcome(end=None, started=True)]


@pytest.mark.parametrize(
    "fail", [None, ProviderError(Provider.CLAUDE, SECRET)], ids=["ok", "failed"]
)
def test_cancelled_start_still_settles_once(fail: Exception | None) -> None:
    outcomes: list[StreamOutcome] = []

    async def main() -> LateAdapter:
        gate = asyncio.Event()
        adapter = LateAdapter(gate, fail)
        relay = StreamRelay()
        start_task = asyncio.create_task(
            relay.start(make_request(), adapter, make_settle(outcomes))
        )
        await asyncio.sleep(0)  # start()가 첫 이벤트를 기다리는 상태가 되게 한다
        start_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start_task
        gate.set()
        await relay.drain()
        return adapter

    adapter = run(main())

    if fail is None:
        assert adapter.finished
        assert outcomes == [StreamOutcome(end=StreamEnd(3, 4, "stop"), started=True)]
    else:
        assert outcomes == [StreamOutcome(end=None, started=False)]


@pytest.mark.parametrize(
    "error",
    [ProviderError(Provider.CLAUDE, SECRET), RuntimeError(SECRET)],
    ids=["provider_error", "unexpected"],
)
def test_failure_midway_sends_error_and_hides_secret(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter([TextDelta("안녕")], error=error)

    async def main() -> list[str]:
        relay = StreamRelay()
        response = await relay.start(make_request(), adapter, make_settle(outcomes))
        chunks = await read_body(response)
        await relay.drain()
        return chunks

    chunks = run(main())
    body = "".join(chunks)

    events = events_of(chunks)
    assert events[-1] == json.dumps(
        {"error": {"code": "provider_error", "message": PROVIDER_ERROR_MESSAGE}},
        ensure_ascii=False,
    )
    assert [e.startswith('{"id"') for e in events[:2]] == [True, True]
    assert "[DONE]" not in body
    assert '"finish_reason":"' not in body
    assert outcomes == [StreamOutcome(end=None, started=True)]
    assert SECRET not in body
    assert SECRET not in caplog.text


def test_stream_ending_without_stream_end_is_provider_failure() -> None:
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter([TextDelta("안녕")])

    async def main() -> list[str]:
        relay = StreamRelay()
        response = await relay.start(make_request(), adapter, make_settle(outcomes))
        chunks = await read_body(response)
        await relay.drain()
        return chunks

    chunks = run(main())

    assert events_of(chunks)[-1].startswith('{"error": {"code": "provider_error"')
    assert "[DONE]" not in "".join(chunks)
    assert outcomes == [StreamOutcome(end=None, started=True)]


def test_timeout_is_provider_failure() -> None:
    outcomes: list[StreamOutcome] = []

    async def main() -> list[str]:
        relay = StreamRelay(time_limit=0.05)
        response = await relay.start(
            make_request(), HangingAdapter(), make_settle(outcomes)
        )
        chunks = await read_body(response)
        await relay.drain()
        return chunks

    chunks = run(main())

    assert events_of(chunks)[-1].startswith('{"error": {"code": "provider_error"')
    assert "[DONE]" not in "".join(chunks)
    assert outcomes == [StreamOutcome(end=None, started=True)]


def test_settle_error_after_first_event_is_called_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter([TextDelta("안녕"), StreamEnd(10, 12, "stop")])

    async def main() -> list[str]:
        relay = StreamRelay()
        settle = make_settle(outcomes, error=RuntimeError(SECRET))
        response = await relay.start(make_request(), adapter, settle)
        chunks = await read_body(response)
        await relay.drain()
        return chunks

    chunks = run(main())
    body = "".join(chunks)

    assert events_of(chunks)[-1] == json.dumps(
        {"error": {"code": "internal_error", "message": INTERNAL_ERROR_MESSAGE}},
        ensure_ascii=False,
    )
    assert "[DONE]" not in body
    assert '"finish_reason":"' not in body
    assert SECRET not in body
    assert SECRET not in caplog.text
    assert outcomes == [StreamOutcome(end=StreamEnd(10, 12, "stop"), started=True)]


def test_settle_error_before_first_event_still_raises_provider_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    outcomes: list[StreamOutcome] = []
    adapter = ScriptedAdapter([])

    async def main() -> None:
        relay = StreamRelay()
        settle = make_settle(outcomes, error=RuntimeError(SECRET))
        with pytest.raises(ProviderError):
            await relay.start(make_request(), adapter, settle)
        await relay.drain()

    run(main())

    assert outcomes == [StreamOutcome(end=None, started=False)]
    assert SECRET not in caplog.text


class GatedAdapter:
    """첫 조각 뒤 gate가 열릴 때까지 멈춘다. 끝까지 읽었는지 finished로 본다."""

    def __init__(self, gate: asyncio.Event) -> None:
        self.gate = gate
        self.finished = False

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        yield TextDelta("첫번째")
        await self.gate.wait()
        yield TextDelta("두번째")
        yield StreamEnd(7, 9, "stop")
        self.finished = True


class LateAdapter:
    """첫 이벤트 전에 gate를 기다린다. fail이 있으면 기다린 뒤 던진다."""

    def __init__(self, gate: asyncio.Event, fail: Exception | None = None) -> None:
        self.gate = gate
        self.fail = fail
        self.finished = False

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        await self.gate.wait()
        if self.fail is not None:
            raise self.fail
        yield TextDelta("안녕")
        yield StreamEnd(3, 4, "stop")
        self.finished = True


def test_client_disconnect_still_settles_with_real_usage() -> None:
    outcomes: list[StreamOutcome] = []

    async def main() -> GatedAdapter:
        gate = asyncio.Event()
        adapter = GatedAdapter(gate)
        relay = StreamRelay()
        app = FastAPI()

        @app.get("/stream")
        async def stream() -> StreamingResponse:
            return await relay.start(make_request(), adapter, make_settle(outcomes))

        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=0, lifespan="off", log_level="warning"
            )
        )
        server_task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        await writer.drain()
        received = b""
        while "첫번째".encode() not in received:
            data = await asyncio.wait_for(reader.read(4096), 5)
            assert data, "첫 조각을 받기 전에 연결이 끊겼다"
            received += data

        # 학생이 첫 내용 조각을 받은 뒤 연결을 끊는다. 회사 스트림은 아직 남아 있다.
        writer.close()
        await writer.wait_closed()
        # 서버가 끊김을 알아챌 때까지 기다린 뒤 gate를 연다.
        while server.server_state.connections:
            await asyncio.sleep(0.01)
        gate.set()

        await relay.drain()
        server.should_exit = True
        await server_task
        return adapter

    adapter = run(main())

    assert adapter.finished
    assert outcomes == [StreamOutcome(end=StreamEnd(7, 9, "stop"), started=True)]
