"""A message whose tool calls run past what the admission runs is not read to its end.

A model can write over a hundred calls into one message until the output cap
stops it, and the admission refuses every call past the per-message limit or
the run's tool-call budget. With ``stream_tool_call_cut_enabled`` the run stops
reading once the calls the admission runs and the first refused one are
complete, and closes the provider request. These scenarios pin that it does so
mid-stream behind the shipped OpenAI-compatible adapter, that what ran is what
would have run with the stream read to its end, that the event stream stays
paired whatever shape the adapter streams calls in, and that the message's
usage and finish reason are kept.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest

from protocore.contracts.llm import LLMRequest, ProviderDelta, ProviderDeltaKind
from protocore.contracts.middleware import RegistrationKind
from protocore.contracts.types import HookEvent, Message, MessageRole, TextBlock, ToolUseBlock
from protocore.hooks import HookManager
from protocore.providers.spend import SpendEnd, SpendEstimate, SpendSettlement
from protocore.runtime import query as _query
from protocore.runtime.events import EventType, TurnEvent
from protocore.tests_support.adapters import InMemoryLLMProvider
from tests.unit.providers._openai_support import FakeServer, chunk_stream, endpoint, sse_response

from .conftest import Scenario, ScenarioFactory, ScriptedTool, default_rc

# ---------------------------------------------------------------------------
# Behind the shipped OpenAI-compatible adapter
# ---------------------------------------------------------------------------


def _call_chunk(index: int) -> dict[str, Any]:
    return {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"c{index}",
                            "type": "function",
                            "function": {"name": "Note", "arguments": json.dumps({"v": str(index)})},
                        }
                    ]
                }
            }
        ]
    }


class _Body:
    """An SSE body the server writes one event at a time, counting what was read."""

    def __init__(self, calls: int | list[dict[str, Any]], *, completion_tokens: int = 8192) -> None:
        self.events = [_call_chunk(i) for i in range(calls)] if isinstance(calls, int) else list(calls)
        self.events.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        self.events.append(
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": completion_tokens,
                    "total_tokens": 1000 + completion_tokens,
                },
            }
        )
        self.sent = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            for event in self.events:
                self.sent += 1
                yield f"data: {json.dumps(event)}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            self.closed = True


class _Ledger:
    """A spend admission that keeps how each call ended."""

    def __init__(self) -> None:
        self.settled: list[SpendSettlement] = []
        self.released: list[SpendEnd] = []

    async def reserve(self, estimate: SpendEstimate) -> str | None:
        return f"r{len(self.settled) + len(self.released)}"

    async def settle(self, reservation: str, settlement: SpendSettlement) -> None:
        self.settled.append(settlement)

    async def release(self, reservation: str, *, outcome: SpendEnd, detail: str) -> None:
        self.released.append(outcome)


def _answer() -> bytes:
    return chunk_stream(
        {"choices": [{"delta": {"content": "done"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}},
    )


async def _run_over_http(
    scenario: ScenarioFactory,
    *,
    cut: bool,
    body: _Body | None = None,
    limit: int = 24,
    more: Sequence[_Body] = (),
) -> dict[str, Any]:
    from protocore.providers.openai_compat import OpenAICompatibleProvider

    body = body or _Body(60)
    observed: list[Any] = []

    async def on_usage(observation: Any) -> None:
        observed.append(observation)

    ledger = _Ledger()
    server = FakeServer(
        *(
            httpx.Response(200, content=each, headers={"content-type": "text/event-stream"})
            for each in (body, *more)
        ),
        sse_response(_answer()),
    )
    provider = OpenAICompatibleProvider(
        endpoint(), client=server.client(), on_usage=on_usage, admission=ledger
    )
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            max_tool_calls_per_turn=limit,
            stream_tool_call_cut_enabled=cut,
            model_context_window=200_000,
        ),
        llm_provider=provider,
    )
    events = [
        event
        async for event in run.engine.run(
            Message(role=MessageRole.user, content_blocks=[TextBlock(text="go")])
        )
    ]
    return {
        "body": body,
        "note": note,
        "events": events,
        "observed": observed,
        "ledger": ledger,
        "engine": run.engine,
    }


def _of(events: Sequence[TurnEvent], kind: EventType) -> list[TurnEvent]:
    return [event for event in events if event.type is kind]


async def test_the_cut_stops_the_http_response_while_the_model_is_still_writing(
    scenario: ScenarioFactory,
) -> None:
    on = await _run_over_http(scenario, cut=True)
    off = await _run_over_http(scenario, cut=False)

    # What ran is the same either way: the first 24 calls.
    assert on["note"].invocations == off["note"].invocations == [{"v": str(i)} for i in range(24)]
    # Read to its end, the server sent all 62 events; cut, the response was
    # closed after the 26th call began, with the rest never written.
    assert off["body"].sent == 62
    assert on["body"].sent == 26
    assert on["body"].closed
    # The event stream stays paired: every tool block that started stopped.
    starts = _of(on["events"], EventType.TOOL_USE_START)
    stops = _of(on["events"], EventType.TOOL_USE_STOP)
    assert len(starts) == len(stops) == 25
    (cut,) = _of(on["events"], EventType.TOOL_CALL_STREAM_CUT)
    assert cut.payload["kept"] == 25
    assert cut.payload["room"] == 24
    assert cut.payload["max_tool_calls_per_turn"] == 24
    assert cut.payload["refused"] == 1
    # The message_stop of the cut message says its usage may be an estimate;
    # one that was read to its end carries no mark.
    cut_stops = [e for e in _of(on["events"], EventType.MESSAGE_STOP) if e.payload["stop_reason"] == "tool_use"]
    assert [e.payload.get("stream_cut") for e in cut_stops] == [True]
    assert all("stream_cut" not in e.payload for e in _of(off["events"], EventType.MESSAGE_STOP))


async def test_a_cut_stream_still_counts_the_output_written_before_the_cut(
    scenario: ScenarioFactory,
) -> None:
    on = await _run_over_http(scenario, cut=True)

    # The server never reported the usage, so the engine charged its estimate
    # of the message, prompt and output, on top of the answer's reported one.
    engine = on["engine"]
    assert engine.total_usage.output_tokens > 1 + 25
    assert engine.total_usage.input_tokens > 10
    # The adapter settled the cut call with its estimate instead of releasing
    # it as a call that reported nothing.
    first = on["ledger"].settled[0]
    assert first.complete is False
    assert first.estimated is True
    assert first.usage["output_tokens"] > 25
    assert first.raw == {}
    assert on["ledger"].released == []
    assert on["observed"][0].estimated is True
    assert "estimated" not in on["observed"][0].normalized
    assert len(on["observed"]) == 2


# ---------------------------------------------------------------------------
# The adapter closes calls in the order they began
# ---------------------------------------------------------------------------


def _fragment(index: int, *, name: str | None = "Note", arguments: str | None = None) -> dict[str, Any]:
    function: dict[str, Any] = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    fragment: dict[str, Any] = {"index": index, "type": "function", "function": function}
    if name is not None:
        fragment["id"] = f"c{index}"
    return fragment


def _chunk_of(*fragments: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"delta": {"tool_calls": list(fragments)}}]}


def _whole(index: int) -> str:
    return json.dumps({"v": str(index)})


#: Calls whose first one is not a whole object when the next one begins, and
#: what the model asked for: the order a reader of the whole stream runs.
_FIRST_NOT_WHOLE: dict[str, tuple[str, dict[str, Any]]] = {
    "empty arguments": ("", {}),
    "fenced arguments": ('```json\n{"v": "0"}\n```', {"v": "0"}),
}


def _first_not_whole(first: str, calls: int) -> list[dict[str, Any]]:
    return [_chunk_of(_fragment(0, arguments=first))] + [
        _chunk_of(_fragment(i, arguments=_whole(i))) for i in range(1, calls)
    ]


def _interleaved() -> list[dict[str, Any]]:
    """The first call's arguments finish only after the second call began."""
    return [
        _chunk_of(_fragment(0, arguments='{"v": '), _fragment(1, arguments=_whole(1))),
        _chunk_of(_fragment(0, name=None, arguments='"0"}')),
        _chunk_of(_fragment(2, arguments=_whole(2))),
        _chunk_of(_fragment(3, arguments=_whole(3))),
    ]


def _tool_order(events: Sequence[TurnEvent]) -> list[tuple[str, str]]:
    kinds = (EventType.TOOL_USE_START, EventType.TOOL_USE_STOP, EventType.TOOL_RESULT)
    return [(event.type.value, event.payload["tool_call_id"]) for event in events if event.type in kinds]


def _ids(events: Sequence[TurnEvent], kind: EventType) -> list[str]:
    return [event.payload["tool_call_id"] for event in _of(events, kind)]


@pytest.mark.parametrize("shape", list(_FIRST_NOT_WHOLE))
@pytest.mark.parametrize("cut", [True, False], ids=["cut-on", "cut-off"])
async def test_a_first_call_not_yet_whole_keeps_the_order_within_the_limits(
    scenario: ScenarioFactory, shape: str, cut: bool
) -> None:
    first, asked = _FIRST_NOT_WHOLE[shape]
    run = await _run_over_http(scenario, cut=cut, body=_Body(_first_not_whole(first, 3)))

    # What a reader of the whole stream runs, in the order the model asked.
    assert run["note"].invocations == [asked, {"v": "1"}, {"v": "2"}]
    assert _ids(run["events"], EventType.TOOL_USE_STOP) == ["c0", "c1", "c2"]
    assert _ids(run["events"], EventType.TOOL_RESULT) == ["c0", "c1", "c2"]
    assert not _of(run["events"], EventType.TOOL_CALL_STREAM_CUT)


@pytest.mark.parametrize("shape", list(_FIRST_NOT_WHOLE))
@pytest.mark.parametrize("cut", [True, False], ids=["cut-on", "cut-off"])
async def test_a_first_call_not_yet_whole_is_run_and_answered_past_the_limit(
    scenario: ScenarioFactory, shape: str, cut: bool
) -> None:
    first, asked = _FIRST_NOT_WHOLE[shape]
    run = await _run_over_http(scenario, cut=cut, limit=2, body=_Body(_first_not_whole(first, 8)))

    # The first two calls run, the first one among them.
    assert run["note"].invocations == [asked, {"v": "1"}]
    events = run["events"]
    starts = _ids(events, EventType.TOOL_USE_START)
    # No call the reader was shown loses its stop, its result or its place in
    # the message.
    assert _ids(events, EventType.TOOL_USE_STOP) == starts
    assert _ids(events, EventType.TOOL_RESULT) == starts
    assert starts[:3] == ["c0", "c1", "c2"]
    message = next(m for m in run["engine"].history if m.role is MessageRole.assistant)
    assert [block.tool_call_id for block in message.content_blocks if isinstance(block, ToolUseBlock)] == starts
    if cut:
        assert starts == ["c0", "c1", "c2"]
        assert _of(events, EventType.TOOL_CALL_STREAM_CUT)
    else:
        assert starts == [f"c{i}" for i in range(8)]


@pytest.mark.parametrize("cut", [True, False], ids=["cut-on", "cut-off"])
async def test_interleaved_fragments_keep_the_order(scenario: ScenarioFactory, cut: bool) -> None:
    run = await _run_over_http(scenario, cut=cut, limit=2, body=_Body(_interleaved()))

    assert run["note"].invocations == [{"v": "0"}, {"v": "1"}]
    starts = _ids(run["events"], EventType.TOOL_USE_START)
    assert _ids(run["events"], EventType.TOOL_USE_STOP) == starts
    assert _ids(run["events"], EventType.TOOL_RESULT) == starts
    assert starts == (["c0", "c1", "c2"] if cut else ["c0", "c1", "c2", "c3"])


async def test_within_the_limits_the_cut_changes_no_event(scenario: ScenarioFactory) -> None:
    """Below its limit the adapter is never asked to close a call early."""
    shapes = (
        *(_first_not_whole(first, 3) for first, _ in _FIRST_NOT_WHOLE.values()),
        _interleaved(),
        [_call_chunk(i) for i in range(3)],
    )
    for events in shapes:
        on = await _run_over_http(scenario, cut=True, body=_Body(events))
        off = await _run_over_http(scenario, cut=False, body=_Body(events))

        def shape(run: dict[str, Any]) -> list[tuple[str, Any, Any]]:
            return [
                (event.type.value, event.payload.get("tool_call_id"), event.payload.get("block_idx"))
                for event in run["events"]
                if event.type not in (EventType.HEARTBEAT, EventType.USAGE_COMMITTED)
            ]

        assert shape(on) == shape(off)
        assert _tool_order(on["events"]) == _tool_order(off["events"])
        assert on["note"].invocations == off["note"].invocations


async def test_a_cut_made_after_the_server_reported_its_usage_charges_that_usage(
    scenario: ScenarioFactory,
) -> None:
    """The server finished the message; the run and the ledger agree on what it cost."""
    events = [
        *_first_not_whole("", 4),
        # Arguments with no name: the call starts only when the stream closes,
        # after the cut, so the loop stops reading before the usage.
        _chunk_of(_fragment(4, name=None, arguments=_whole(4))),
    ]
    run = await _run_over_http(scenario, cut=True, limit=2, body=_Body(events))

    assert run["note"].invocations == [{}, {"v": "1"}]
    assert run["body"].closed
    first = run["ledger"].settled[0]
    assert first.estimated is False
    assert (first.usage["input_tokens"], first.usage["output_tokens"]) == (1000, 8192)
    assert run["ledger"].released == []
    # The cut message's reported usage plus the answer's, nothing estimated.
    engine = run["engine"]
    assert engine.total_usage.input_tokens == 1000 + 10
    assert engine.total_usage.output_tokens == 8192 + 1


# ---------------------------------------------------------------------------
# An adapter that streams every start first and every stop with the finish
# ---------------------------------------------------------------------------


class _DeltaProvider(InMemoryLLMProvider):
    """Streams scripted provider deltas, one list per request, then a plain answer."""

    def __init__(self, *streams: list[ProviderDelta]) -> None:
        super().__init__()
        self._delta_streams = list(streams)
        self.read: list[int] = []

    async def stream_with_tools(self, request: LLMRequest) -> AsyncIterator[Any]:  # type: ignore[override]
        if not self._delta_streams:
            async for event in super().stream_with_tools(request):
                yield event
            return
        stream = self._delta_streams.pop(0)
        self.read.append(0)
        for delta in stream:
            self.read[-1] += 1
            yield delta


def _batched(
    count: int,
    *,
    finish: str = "length",
    cut_last: bool = True,
    partial: Sequence[int] = (),
    usage: dict[str, Any] | None = None,
) -> list[ProviderDelta]:
    """Every call's start and arguments first, every stop with the finish (``count`` calls)."""
    deltas: list[ProviderDelta] = []
    for i in range(count):
        deltas.append(ProviderDelta(kind=ProviderDeltaKind.tool_use_start, tool_call_id=f"n-{i}", tool_name="Note"))
        deltas.append(
            ProviderDelta(
                kind=ProviderDeltaKind.tool_use_input,
                tool_call_id=f"n-{i}",
                tool_input_delta=json.dumps({"v": str(i)}),
            )
        )
    for i in range(count):
        truncated = (cut_last and i == count - 1) or i in partial
        deltas.append(
            ProviderDelta(
                kind=ProviderDeltaKind.tool_use_stop,
                tool_call_id=f"n-{i}",
                tool_name="Note",
                tool_input_final={} if truncated else {"v": str(i)},
                is_block_end=True,
                truncated_by_output_cap=truncated and finish == "length",
                args_partial_truncated=truncated,
            )
        )
    deltas.append(
        ProviderDelta(
            kind=ProviderDeltaKind.usage,
            usage=usage or {"input_tokens": 700, "output_tokens": 4000},
        )
    )
    deltas.append(ProviderDelta(kind=ProviderDeltaKind.finish, finish_reason=finish))  # type: ignore[arg-type]
    return deltas


def _turn_ends(registry: HookManager) -> list[dict[str, Any]]:
    ends: list[dict[str, Any]] = []
    registry.register(
        HookEvent.turn_end,
        RegistrationKind.observe,
        lambda ctx: ends.append(dict(ctx.payload)),
        owner="audit",
    )
    return ends


async def _run_batched(
    scenario: ScenarioFactory, stream: list[ProviderDelta], *, cut: bool, **rc: Any
) -> tuple[Scenario, ScriptedTool, _DeltaProvider, list[dict[str, Any]]]:
    provider = _DeltaProvider(stream)
    provider.queue_response(text="done")
    registry = HookManager()
    ends = _turn_ends(registry)
    note = ScriptedTool(tool_name="Note", description="record a note")
    rc.setdefault("max_tool_calls_per_turn", 4)
    run = scenario(
        tools=[note],
        rc=default_rc(typed_hooks_enabled=True, stream_tool_call_cut_enabled=cut, **rc),
        llm_provider=provider,
        lifecycle_hooks=registry,
    )
    await run.run("note")
    return run, note, provider, ends


async def test_a_batch_streamed_at_the_end_keeps_its_finish_usage_and_paired_blocks(
    scenario: ScenarioFactory,
) -> None:
    run, note, provider, ends = await _run_batched(scenario, _batched(12), cut=True)

    assert [call["v"] for call in note.invocations] == ["0", "1", "2", "3"]
    # Only the calls kept were ever shown: five started, five stopped.
    assert [e.payload["tool_call_id"] for e in run.events_of(EventType.TOOL_USE_START)] == [
        f"n-{i}" for i in range(5)
    ]
    assert len(run.events_of(EventType.TOOL_USE_STOP)) == 5
    assert [r.tool_call_id for r in run.tool_results()] == [f"n-{i}" for i in range(5)]
    # The stream had already finished, so everything after the cut was read:
    # the provider's finish and usage are the message's own.
    assert provider.read == [len(_batched(12))]
    assert ends[0]["finish_reason"] == "length"
    assert ends[0]["stream_cut"] is True
    assert run.engine.total_usage.output_tokens >= 4000
    # A length finish over calls that are all whole is not a message to resume.
    assert run.engine._max_output_recovery_count == 0
    assert "tool_call_fan_out_closed" not in run.state_reasons()
    assert run.history_texts()[-1] == "done"


class _FailingAfter(_DeltaProvider):
    """Streams start/stop pairs, then fails as a dropped connection would."""

    async def stream_with_tools(self, request: LLMRequest) -> AsyncIterator[Any]:  # type: ignore[override]
        if not self._delta_streams:
            async for event in super().stream_with_tools(request):
                yield event
            return
        for delta in self._delta_streams.pop(0):
            yield delta
        raise RuntimeError("connection dropped")


def _pairs(count: int) -> list[ProviderDelta]:
    deltas: list[ProviderDelta] = []
    for i in range(count):
        deltas.append(ProviderDelta(kind=ProviderDeltaKind.tool_use_start, tool_call_id=f"n-{i}", tool_name="Note"))
        deltas.append(
            ProviderDelta(
                kind=ProviderDeltaKind.tool_use_stop,
                tool_call_id=f"n-{i}",
                tool_name="Note",
                tool_input_final={"v": str(i)},
                is_block_end=True,
            )
        )
    return deltas


async def test_a_stream_that_fails_after_the_cut_keeps_the_calls_it_had(
    scenario: ScenarioFactory, caplog: pytest.LogCaptureFixture
) -> None:
    provider = _FailingAfter(_pairs(3))
    provider.queue_response(text="done")
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2), llm_provider=provider)

    await run.run("note")

    assert [call["v"] for call in note.invocations] == ["0", "1"]
    assert [r.tool_call_id for r in run.tool_results()] == ["n-0", "n-1", "n-2"]
    assert not run.events_of(EventType.ERROR)
    assert "tool_call_stream.failed_after_cut" in caplog.text
    assert run.history_texts()[-1] == "done"


async def test_a_held_call_is_shown_when_an_earlier_one_was_not_counted(
    scenario: ScenarioFactory,
) -> None:
    """A call cut short does not count, so the call held behind it is within the room."""
    run, note, _provider, _ends = await _run_batched(
        scenario, _batched(9, partial=(1,), cut_last=False, finish="stop"), cut=True
    )
    _off_run, off_note, _p, _e = await _run_batched(
        scenario, _batched(9, partial=(1,), cut_last=False, finish="stop"), cut=False
    )

    assert note.invocations == off_note.invocations
    starts = [e.payload["tool_call_id"] for e in run.events_of(EventType.TOOL_USE_START)]
    stops = [e.payload["tool_call_id"] for e in run.events_of(EventType.TOOL_USE_STOP)]
    assert starts == [f"n-{i}" for i in range(6)]
    assert sorted(stops) == sorted(starts)


async def test_a_message_within_its_room_streams_exactly_as_with_the_cut_off(
    scenario: ScenarioFactory,
) -> None:
    on, on_note, _p, on_ends = await _run_batched(scenario, _batched(3, finish="tool_use", cut_last=False), cut=True)
    off, off_note, _q, off_ends = await _run_batched(
        scenario, _batched(3, finish="tool_use", cut_last=False), cut=False
    )

    def shape(run: Scenario) -> list[tuple[str, Any]]:
        return [
            (event.type.value, event.payload.get("tool_call_id"))
            for event in run.events
            if event.type not in (EventType.HEARTBEAT, EventType.USAGE_COMMITTED)
        ]

    assert shape(on) == shape(off)
    assert on_note.invocations == off_note.invocations
    assert on_ends == off_ends
    assert not on.events_of(EventType.TOOL_CALL_STREAM_CUT)


# ---------------------------------------------------------------------------
# What ran is what would have run
# ---------------------------------------------------------------------------


def _fan_out(count: int, prefix: str, *, cut_call: bool, finish: str) -> list[Any]:
    from protocore.contracts.llm import LLMStreamEvent

    events = [LLMStreamEvent(name="message_start", payload={})]
    calls = [(f"{prefix}-{i}", {"v": str(i)}, False) for i in range(count)]
    if cut_call:
        calls.append((f"{prefix}-cut", {}, True))
    for call_id, arguments, truncated in calls:
        events.append(LLMStreamEvent(name="tool_use_start", payload={"tool_call_id": call_id, "tool_name": "Note"}))
        events.append(
            LLMStreamEvent(
                name="tool_use_stop",
                payload={
                    "tool_call_id": call_id,
                    "final_input": arguments,
                    "truncated_by_output_cap": truncated and finish == "length",
                    "args_partial_truncated": truncated,
                },
            )
        )
    events.append(LLMStreamEvent(name="message_stop", payload={"stop_reason": finish}))
    return events


#: limit, then each message: (calls, ends with a call the output cap cut,
#: finish, prose ahead of the calls).
_Message = tuple[int, bool, str, bool]
_SHAPES: dict[str, tuple[int, list[_Message]]] = {
    "a runaway cut by the output cap": (4, [(30, True, "length", False)]),
    "a runaway read whole": (4, [(9, False, "end_turn", False)]),
    "a repeated fan-out cut under an ordinary finish": (3, [(3, True, "end_turn", False)] * 4),
    "a repeated runaway closed by the output cap": (4, [(6, True, "length", False)] * 2),
    "a re-ask that is whole, then a fresh batch": (
        3,
        [(2, True, "end_turn", False), (4, False, "end_turn", False), (3, False, "end_turn", False)],
    ),
    "a runaway, then a new batch": (3, [(8, True, "length", False), (5, False, "end_turn", False)]),
    "a lone call after a runaway": (2, [(5, False, "end_turn", False), (1, False, "end_turn", False)]),
}


async def _invocations(
    scenario: ScenarioFactory, limit: int, messages: list[_Message], *, cut: bool
) -> list[Any]:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=limit, stream_tool_call_cut_enabled=cut, soft_stop_enabled=False),
    )
    for index, (count, cut_call, finish, prose) in enumerate(messages):
        stream = _fan_out(count, f"m{index}", cut_call=cut_call, finish=finish)
        run.llm.queue_scripted_stream(_with_prose(stream, "next pages") if prose else stream)
    run.llm.queue_response(text="done")
    await run.run("note")
    assert run.history_texts()[-1] == "done"
    starts = {e.payload["tool_call_id"] for e in run.events_of(EventType.TOOL_USE_START)}
    stops = {e.payload["tool_call_id"] for e in run.events_of(EventType.TOOL_USE_STOP)}
    assert starts == stops
    return note.invocations


@pytest.mark.parametrize("shape", list(_SHAPES))
async def test_what_runs_is_the_same_with_the_cut_on_and_off(scenario: ScenarioFactory, shape: str) -> None:
    limit, messages = _SHAPES[shape]
    on = await _invocations(scenario, limit, messages, cut=True)
    off = await _invocations(scenario, limit, messages, cut=False)
    assert on == off


#: Read to its end, a message with prose that the output cap cut is resumed,
#: and the message after it spends what is left of its limit. A cut message
#: never learns the finish it would have had, so the message after it always
#: has a limit of its own, as after any message that ended normally: it runs
#: every call it would have run read to the end, and the ones its own limit
#: admits. Limit, messages, what runs with the cut on.
_FRESH_AFTER_A_CUT: dict[str, tuple[int, list[_Message], list[str]]] = {
    "a runaway with prose resumed after the output cap": (
        4,
        [(6, True, "length", True)] * 2,
        ["0", "1", "2", "3", "0", "1", "2", "3"],
    ),
    "a runaway with prose, then its re-ask": (
        3,
        [(8, True, "length", True), (5, False, "end_turn", False)],
        ["0", "1", "2", "0", "1", "2"],
    ),
}


@pytest.mark.parametrize("shape", list(_FRESH_AFTER_A_CUT))
async def test_the_message_after_a_cut_one_has_a_limit_of_its_own(scenario: ScenarioFactory, shape: str) -> None:
    limit, messages, expected = _FRESH_AFTER_A_CUT[shape]
    on = await _invocations(scenario, limit, messages, cut=True)
    off = await _invocations(scenario, limit, messages, cut=False)
    assert [call["v"] for call in on] == expected
    # Never fewer: what ran read to the end ran with the cut too, first.
    assert on[: len(off)] == off


def _with_prose(events: list[Any], text: str) -> list[Any]:
    from protocore.contracts.llm import LLMStreamEvent

    events[1:1] = [
        LLMStreamEvent(name="content_block_start", payload={"kind": "text"}),
        LLMStreamEvent(name="content_block_delta", payload={"text": text}),
        LLMStreamEvent(name="content_block_stop", payload={}),
    ]
    return events


@pytest.mark.parametrize("prose", [True, False], ids=["prose", "calls-only"])
async def test_every_runaway_message_is_cut_and_the_next_has_its_own_limit(
    scenario: ScenarioFactory, prose: bool
) -> None:
    """A message after a cut one is read and limited like any new message.

    Read to its end, the first message ends with an ordinary finish, which
    leaves the second a limit of its own; cut, it does the same whether or not
    it had prose. The second message runs past its limit too, so it is cut as
    well.
    """
    ran: dict[bool, list[str]] = {}
    for cut in (True, False):
        note = ScriptedTool(tool_name="Note", description="record a note")
        run = scenario(
            tools=[note], rc=default_rc(max_tool_calls_per_turn=3, stream_tool_call_cut_enabled=cut)
        )
        first = _fan_out(6, "a", cut_call=False, finish="end_turn")
        run.llm.queue_scripted_stream(_with_prose(first, "looking these up") if prose else first)
        run.llm.queue_scripted_stream(_fan_out(5, "b", cut_call=False, finish="end_turn"))
        run.llm.queue_response(text="done")

        await run.run("note")

        assert len(run.events_of(EventType.TOOL_CALL_STREAM_CUT)) == (2 if cut else 0)
        ran[cut] = [call["v"] for call in note.invocations]
        assert run.engine._message_calls_carried is False
    assert ran[True] == ran[False] == ["0", "1", "2", "0", "1", "2"]


def _prose_and_calls(calls: int) -> list[dict[str, Any]]:
    return [{"choices": [{"delta": {"content": "Let me look at all of these."}}]}] + [
        _call_chunk(i) for i in range(calls)
    ]


async def test_a_loop_of_prose_and_runaway_fan_outs_is_cut_every_message(scenario: ScenarioFactory) -> None:
    """Four messages of prose and twenty calls, four calls a message."""
    outcome: dict[bool, Any] = {}
    for cut in (True, False):
        bodies = [_Body(_prose_and_calls(20)) for _ in range(4)]
        run = await _run_over_http(scenario, cut=cut, limit=4, body=bodies[0], more=bodies[1:])
        outcome[cut] = (len(run["note"].invocations), [body.sent for body in bodies], run["events"])

    on_calls, on_read, on_events = outcome[True]
    off_calls, off_read, off_events = outcome[False]
    # As many calls run as read to the end, four in each message.
    assert on_calls == off_calls == 16
    assert off_read == [23] * 4
    # Every message is stopped at its first refused call.
    assert len(_of(on_events, EventType.TOOL_CALL_STREAM_CUT)) == 4
    assert all(read < 23 for read in on_read)
    assert not _of(off_events, EventType.TOOL_CALL_STREAM_CUT)


async def test_no_message_is_cut_while_a_wind_down_is_in_force(scenario: ScenarioFactory) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(leader_tool_call_soft_cap=1, max_tool_calls_per_turn=24))
    run.llm.queue_multi_tool_call_response(tool_calls=[("e-0", "Note", {"v": "e"})])
    run.llm.queue_scripted_stream(_fan_out(6, "w", cut_call=False, finish="end_turn"))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert not run.events_of(EventType.TOOL_CALL_STREAM_CUT)


async def test_a_cut_message_the_terminal_call_ends_leaves_no_carried_count(
    scenario: ScenarioFactory,
) -> None:
    from protocore.contracts.types import TERMINAL_TOOL_METADATA_KEY

    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = ScriptedTool(tool_name="Finalize", content="filed", metadata={TERMINAL_TOOL_METADATA_KEY: True})
    run = scenario(
        tools=[note, finish],
        rc=default_rc(max_tool_calls_per_turn=2),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_multi_tool_call_response(
        tool_calls=[("n-0", "Note", {"v": "0"}), ("f-0", "Finalize", {"v": "x"}), ("n-1", "Note", {}), ("n-2", "Note", {})],
        text_prefix="Filing it.",
    )

    await run.run("finish")

    assert run.events_of(EventType.TOOL_CALL_STREAM_CUT)
    assert len(finish.invocations) == 1
    assert run.engine._message_calls_carried is False


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------


async def test_a_stream_that_cannot_be_closed_is_left_and_logged() -> None:
    class _Stubborn:
        async def aclose(self) -> None:
            raise RuntimeError("already gone")

    await _query._close_provider_streams(_Stubborn(), object())


async def test_the_adapter_closes_the_streams_behind_it_when_it_is_closed() -> None:
    from protocore.contracts.llm import LLMStreamEvent

    closed: list[str] = []

    async def events() -> AsyncIterator[LLMStreamEvent]:
        try:
            yield LLMStreamEvent(name="content_block_start", payload={"kind": "text"})
            yield LLMStreamEvent(name="content_block_delta", payload={"text": "a"})
            yield LLMStreamEvent(name="content_block_delta", payload={"text": "b"})
        finally:
            closed.append("events")

    async def deltas() -> AsyncIterator[ProviderDelta]:
        try:
            yield ProviderDelta(kind=ProviderDeltaKind.text, content="a")
            yield ProviderDelta(kind=ProviderDeltaKind.text, content="b")
        finally:
            closed.append("deltas")

    for source in (events(), deltas()):
        adapter = _query._as_provider_deltas(source)
        first = await adapter.__anext__()
        assert first.kind in (ProviderDeltaKind.text, ProviderDeltaKind.progress)
        await adapter.aclose()  # type: ignore[attr-defined]
    assert closed == ["events", "deltas"]
