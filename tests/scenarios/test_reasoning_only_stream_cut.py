"""A message that only reasons is recovered once it has reasoned enough, not at the output cap.

A model can fill a whole call's output cap with reasoning and write neither an
answer nor a tool call; the round is discarded and asked again with the
reasoning-only recovery. With ``reasoning_only_stream_cut_ratio`` the run
stops reading such a message at that fraction of its output cap in reasoning
tokens, closes the provider request and retries the round with the recovery's
control change. These scenarios pin that it does so mid-stream behind the
shipped OpenAI-compatible adapter, that the cut call is settled rather than
dropped and marked as the run's cut, that no "limit reached" note goes in,
that a message which has begun to answer is never cut, that deep mode is never
watched, and that the setting at 0 reads every stream as before.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest

from protocore.contracts.llm import (
    LLMRequest,
    ProviderDelta,
    ProviderDeltaKind,
    StreamCutNotice,
    stream_cut_notice,
)
from protocore.contracts.middleware import RegistrationKind
from protocore.contracts.turn_policy import STREAM_CUT_REASONING_ONLY
from protocore.contracts.types import (
    SYNTHETIC_RECOVERY_METADATA_KEY,
    SYNTHETIC_RECOVERY_REASONING_CUT,
    HookEvent,
    Message,
    MessageRole,
    TextBlock,
)
from protocore.hooks import HookManager
from protocore.providers.spend import SpendEnd, SpendEstimate, SpendSettlement
from protocore.runtime import forced_terminal as _forced_terminal
from protocore.runtime import query as _query
from protocore.runtime.events import EventType, TurnEvent
from protocore.runtime.loop_state import LoopState
from protocore.runtime.token_counting import estimate_tokens
from tests.unit.providers._openai_support import FakeServer, endpoint

from .conftest import ScenarioFactory, ScriptedTool, default_rc

#: One reasoning chunk: 40 characters of Latin prose, 10 estimated tokens.
_THOUGHT = "let me weigh the next step once more ok "
_THOUGHT_TOKENS = 10
#: Reasoning chunks in a message that runs to the cap: about 6 000 tokens.
_RUNAWAY_CHUNKS = 600
#: The output cap of every request these scenarios make.
_MAX_TOKENS = 50_000
_LIMIT = 1_000
#: The ratio that puts the limit at ``_LIMIT`` tokens of ``_MAX_TOKENS``.
_RATIO = _LIMIT / _MAX_TOKENS
#: Chunks a runaway server writes before it is cut: the reasoning up to the
#: limit, read whole, and the one reasoning chunk past it that stops the read.
_CUT_AT = _LIMIT // _THOUGHT_TOKENS + 1
#: One reasoning chunk that alone carries more tokens than the limit.
_OVERSIZED = "x " * 4000


def _reasoning(n: int) -> list[dict[str, Any]]:
    return [{"choices": [{"delta": {"reasoning_content": _THOUGHT}}]} for _ in range(n)]


def _text(content: str) -> dict[str, Any]:
    return {"choices": [{"delta": {"content": content}}]}


def _call(name: str, arguments: dict[str, Any], index: int = 0) -> dict[str, Any]:
    fragment = {
        "index": index,
        "id": f"c{index}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    return {"choices": [{"delta": {"tool_calls": [fragment]}}]}


class _Body(httpx.AsyncByteStream):
    """An SSE body the server writes one event at a time, counting what was read.

    ``closed`` is set when the client closes the response, and only then.
    """

    def __init__(
        self,
        events: Sequence[dict[str, Any]],
        *,
        finish: str,
        completion_tokens: int,
    ) -> None:
        self.events = list(events)
        self.events.append({"choices": [{"delta": {}, "finish_reason": finish}]})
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
        for event in self.events:
            self.sent += 1
            yield f"data: {json.dumps(event)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


def _runaway() -> _Body:
    """Reasoning until the output cap, and nothing else."""
    return _Body(_reasoning(_RUNAWAY_CHUNKS), finish="length", completion_tokens=8192)


def _answer(text: str = "done") -> _Body:
    return _Body([_text(text)], finish="stop", completion_tokens=1)


def _oversized_reasoning() -> dict[str, Any]:
    return {"choices": [{"delta": {"reasoning_content": _OVERSIZED}}]}


def _recovery_notes(engine: Any) -> list[Message]:
    return [m for m in engine.history if m.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY)]


def _recoveries(events: Sequence[TurnEvent]) -> list[tuple[Any, Any, Any]]:
    return [
        (e.payload.get("reason"), e.payload.get("round"), e.payload.get("changed"))
        for e in events
        if e.type is EventType.STATE_CHANGED and e.payload.get("reason")
    ]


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


async def _run_over_http(
    scenario: ScenarioFactory,
    *bodies: _Body,
    ratio: float = _RATIO,
    effort: str = "high",
    tools: Sequence[ScriptedTool] = (),
    **rc: Any,
) -> dict[str, Any]:
    from protocore.providers.openai_compat import OpenAICompatibleProvider

    ledger = _Ledger()
    registry = HookManager()
    hooks: list[tuple[HookEvent, dict[str, Any]]] = []
    for hook in (HookEvent.response_received, HookEvent.turn_end):
        registry.register(
            hook,
            RegistrationKind.observe,
            lambda ctx, hook=hook: hooks.append((hook, dict(ctx.payload))),
            owner="audit",
        )
    server = FakeServer(
        *(
            httpx.Response(200, stream=body, headers={"content-type": "text/event-stream"})
            for body in bodies
        )
    )
    provider = OpenAICompatibleProvider(endpoint(), client=server.client(), admission=ledger)
    run = scenario(
        tools=list(tools),
        rc=default_rc(
            model_context_window=200_000,
            reasoning_only_stream_cut_ratio=ratio,
            typed_hooks_enabled=True,
            **rc,
        ),
        llm_provider=provider,
        lifecycle_hooks=registry,
    )
    run.engine.apply_live_controls(thinking_enabled=True, reasoning_effort=effort)
    events = [
        event
        async for event in run.engine.run(
            Message(role=MessageRole.user, content_blocks=[TextBlock(text="go")])
        )
    ]
    return {
        "events": events,
        "engine": run.engine,
        "server": server,
        "ledger": ledger,
        "hooks": hooks,
    }


def _retries(events: Sequence[TurnEvent]) -> list[TurnEvent]:
    return [
        event
        for event in events
        if event.type is EventType.STATE_CHANGED
        and event.payload.get("reason") == "reasoning_length_cut_retry"
    ]


def _nudges(engine: Any) -> list[Message]:
    return [
        m
        for m in engine.history
        if m.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY) == SYNTHETIC_RECOVERY_REASONING_CUT
    ]


def _hook_payloads(run: dict[str, Any], hook: HookEvent) -> list[dict[str, Any]]:
    return [payload for fired, payload in run["hooks"] if fired is hook]


def _answer_text(engine: Any) -> str:
    return "".join(
        block.text
        for message in engine.history
        if message.role is MessageRole.assistant
        for block in message.content_blocks
        if isinstance(block, TextBlock)
    )


# ---------------------------------------------------------------------------
# Behind the shipped OpenAI-compatible adapter
# ---------------------------------------------------------------------------


async def test_a_runaway_is_closed_at_the_limit_and_recovered(
    scenario: ScenarioFactory, caplog: pytest.LogCaptureFixture
) -> None:
    runaway = _runaway()
    run = await _run_over_http(scenario, runaway, _answer())

    # The response was closed once the reasoning had reached the limit, the
    # ratio's share of the request's cap, and went on: about a sixth of the
    # 600 chunks the server would have written, and one chunk more.
    bodies = run["server"].bodies()
    assert bodies[0]["max_tokens"] == _MAX_TOKENS
    assert runaway.closed
    assert runaway.sent == _CUT_AT
    # The recovery's control change ran on it: one retry at lower effort, with
    # the reasoning discarded. The message never reached its output limit, so
    # nothing tells the model it did.
    engine = run["engine"]
    retries = _retries(run["events"])
    assert [(e.payload["round"], e.payload["changed"]) for e in retries] == [
        (1, "reasoning_effort=low")
    ]
    assert retries[0].payload["reasoning_content_chars"] == len(_THOUGHT) * (runaway.sent - 1)
    assert retries[0].payload["stream_cut_reason"] == STREAM_CUT_REASONING_ONLY
    assert len(bodies) == 2
    assert bodies[1]["reasoning_effort"] == "low"
    assert bodies[1]["messages"] == bodies[0]["messages"]
    assert not [m for m in engine.history if m.role is MessageRole.assistant and m.reasoning_content]
    assert _nudges(engine) == []
    assert engine.state is LoopState.COMPLETED
    assert _answer_text(engine) == "done"
    # The cut message is marked as the run's cut, and as which one.
    cut_marks = {"finish_reason": "length", "stream_cut": True, "stream_cut_reason": "reasoning_only"}
    for hook in (HookEvent.response_received, HookEvent.turn_end):
        first, second = _hook_payloads(run, hook)
        assert {k: first.get(k) for k in cut_marks} == cut_marks, hook
        assert "stream_cut" not in second and "stream_cut_reason" not in second, hook
    # What the A/B reads off the log: the cut, the numbers it was made on and
    # the retry it leads to; and the estimate it was charged, under its name.
    cut_line = next(
        r.getMessage() for r in caplog.records if "DIAG query.reasoning_only_stream.cut" in r.getMessage()
    )
    for field in (
        "round=1 ",
        "change=reasoning_effort=low ",
        f"reasoning_chars={len(_THOUGHT) * (runaway.sent - 1)} ",
        f"limit={_LIMIT} ",
        f"ratio={_RATIO} ",
        f"max_tokens={_MAX_TOKENS}",
    ):
        assert field in cut_line, field
    assert "DIAG query.reasoning_only_stream.estimated_usage" in caplog.text
    assert "DIAG query.tool_call_stream.estimated_usage" not in caplog.text


async def test_the_cut_call_is_settled_not_released(scenario: ScenarioFactory) -> None:
    run = await _run_over_http(scenario, _runaway(), _answer())

    # The server never reported usage for the cut call, so the adapter settled
    # it with its estimate of what was written, and the run was charged.
    first = run["ledger"].settled[0]
    assert first.estimated is True
    assert first.complete is False
    assert first.usage["output_tokens"] >= _LIMIT - _THOUGHT_TOKENS
    assert first.finish_reason == "length"
    assert run["ledger"].released == []
    # The run charges its own estimate, the delta past the limit included:
    # the reasoning it was cut on, whole, and the answer's one token.
    written = _THOUGHT * _CUT_AT
    charged = estimate_tokens(written, run["engine"].config.rc)
    assert charged >= _LIMIT
    assert run["engine"].total_usage.output_tokens == charged + 1
    # A call the server finished carries no loop finish.
    assert run["ledger"].settled[1].finish_reason is None


async def test_the_second_retry_turns_thinking_off_as_at_the_cap(scenario: ScenarioFactory) -> None:
    first, second = _runaway(), _runaway()
    run = await _run_over_http(scenario, first, second, _answer())

    assert first.sent == second.sent == _CUT_AT
    assert [e.payload["changed"] for e in _retries(run["events"])] == [
        "reasoning_effort=low",
        "thinking=off",
    ]
    assert _nudges(run["engine"]) == []
    assert _answer_text(run["engine"]) == "done"


async def test_a_cut_at_the_cap_after_a_watch_cut_keeps_its_own_recovery(
    scenario: ScenarioFactory,
) -> None:
    # Round one is cut by the watch. Round two reasons briefly and the server
    # ends it with a length finish: that round is recovered as a cut at the
    # cap, with no cut mark.
    first = _runaway()
    second = _Body(_reasoning(5), finish="length", completion_tokens=8192)
    run = await _run_over_http(scenario, first, second, _answer())

    retries = _retries(run["events"])
    assert [e.payload["changed"] for e in retries] == ["reasoning_effort=low", "thinking=off"]
    assert retries[0].payload["stream_cut_reason"] == STREAM_CUT_REASONING_ONLY
    assert "stream_cut_reason" not in retries[1].payload
    # The nudge goes in only in round one, and round one was the watch's.
    assert _nudges(run["engine"]) == []


async def test_one_reasoning_chunk_past_the_limit_then_the_answer_is_read_to_its_end(
    scenario: ScenarioFactory,
) -> None:
    # A provider that sends the whole reasoning as one chunk, then the answer:
    # the chunk that reaches the limit is read, and the answer that follows
    # stands the watch down. Nothing is cut, re-asked or added to the prompt.
    body = _Body([_oversized_reasoning(), _text("the answer")], finish="stop", completion_tokens=4100)
    run = await _run_over_http(scenario, body)

    assert body.sent == len(body.events)
    assert len(run["server"].bodies()) == 1
    assert _recoveries(run["events"]) == []
    assert _recovery_notes(run["engine"]) == []
    assert run["engine"].state is LoopState.COMPLETED
    assert _answer_text(run["engine"]) == "the answer"
    for _hook, payload in run["hooks"]:
        assert "stream_cut" not in payload


async def test_an_answer_that_begins_in_the_chunk_after_the_limit_is_read_to_its_end(
    scenario: ScenarioFactory,
) -> None:
    # The chunk after the one that reached the limit ends the reasoning and
    # begins the answer, as a reasoning parser under speculative decoding
    # sends it. The answer has begun: nothing is cut or re-asked, and the run
    # is charged what the provider settled.
    combined = {"choices": [{"delta": {"reasoning_content": " done.", "content": "The answer"}}]}
    body = _Body([_oversized_reasoning(), combined, _text(" is 42")], finish="stop", completion_tokens=4200)
    run = await _run_over_http(scenario, body, _answer("retry answer"))

    assert body.sent == len(body.events)
    assert len(run["server"].bodies()) == 1
    assert _recoveries(run["events"]) == []
    assert not _retries(run["events"])
    assert _answer_text(run["engine"]) == "The answer is 42"
    for _hook, payload in run["hooks"]:
        assert "stream_cut" not in payload
    (settled,) = run["ledger"].settled
    assert settled.estimated is False
    assert settled.usage["output_tokens"] == 4200
    assert run["engine"].total_usage.output_tokens == settled.usage["output_tokens"]


async def test_a_tool_call_that_begins_in_the_chunk_after_the_limit_is_run(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    fragment = _call("Note", {"v": "1"})["choices"][0]["delta"]["tool_calls"]
    combined = {"choices": [{"delta": {"reasoning_content": " ok.", "tool_calls": fragment}}]}
    body = _Body([_oversized_reasoning(), combined], finish="tool_calls", completion_tokens=4200)
    run = await _run_over_http(scenario, body, _answer(), tools=[note])

    assert body.sent == len(body.events)
    assert note.invocations == [{"v": "1"}]
    assert not _retries(run["events"])
    assert len(run["server"].bodies()) == 2
    first = _hook_payloads(run, HookEvent.response_received)[0]
    assert "stream_cut" not in first
    assert [s.estimated for s in run["ledger"].settled] == [False, False]
    assert run["engine"].total_usage.output_tokens == sum(
        s.usage["output_tokens"] for s in run["ledger"].settled
    )


async def test_one_reasoning_chunk_past_the_limit_then_more_reasoning_is_cut_and_recovered(
    scenario: ScenarioFactory,
) -> None:
    # The first reasoning chunk alone reaches the limit and is read; the next
    # reasoning chunk stops the read. The round has reasoning, so it is the
    # reasoning-only recovery's: a control change per round, charged against
    # its retries, and never the prompt that asks the model to resume.
    first = _Body([_oversized_reasoning(), *_reasoning(10)], finish="length", completion_tokens=8192)
    second = _Body([_oversized_reasoning(), *_reasoning(10)], finish="length", completion_tokens=8192)
    run = await _run_over_http(scenario, first, second, _answer())

    assert first.closed and second.closed
    assert first.sent == second.sent == 2
    retries = _retries(run["events"])
    assert [(e.payload["round"], e.payload["changed"]) for e in retries] == [
        (1, "reasoning_effort=low"),
        (2, "thinking=off"),
    ]
    assert [e.payload["stream_cut_reason"] for e in retries] == [STREAM_CUT_REASONING_ONLY] * 2
    assert retries[0].payload["reasoning_content_chars"] == len(_OVERSIZED)
    assert [r for r, _, _ in _recoveries(run["events"])] == ["reasoning_length_cut_retry"] * 2
    assert _recovery_notes(run["engine"]) == []
    bodies = run["server"].bodies()
    assert bodies[1]["messages"] == bodies[0]["messages"] == bodies[2]["messages"]
    assert _answer_text(run["engine"]) == "done"


async def test_oversized_reasoning_chunks_follow_the_ladder_of_the_cap(
    scenario: ScenarioFactory,
) -> None:
    # Every message opens with a reasoning chunk past the limit and reasons
    # on to the cap. Cut or not, the run walks the same recovery: effort
    # lowered, thinking off, then the wind-down, with no resume prompt.
    def bodies() -> list[_Body]:
        return [
            _Body([_oversized_reasoning(), *_reasoning(10)], finish="length", completion_tokens=8192)
            for _ in range(6)
        ] + [_answer()]

    cut = await _run_over_http(scenario, *bodies())
    cap = await _run_over_http(scenario, *bodies(), ratio=0)

    assert _recoveries(cut["events"]) == _recoveries(cap["events"])
    assert _recoveries(cut["events"])[:2] == [
        ("reasoning_length_cut_retry", 1, "reasoning_effort=low"),
        ("reasoning_length_cut_retry", 2, "thinking=off"),
    ]
    assert len(cut["server"].bodies()) == len(cap["server"].bodies())
    assert cut["engine"].state is cap["engine"].state
    # The cap's own first round adds the nudge; the cut rounds add nothing.
    assert _recovery_notes(cut["engine"]) == []
    assert [m.metadata[SYNTHETIC_RECOVERY_METADATA_KEY] for m in _recovery_notes(cap["engine"])] == [
        SYNTHETIC_RECOVERY_REASONING_CUT
    ]


async def test_a_message_that_answers_after_reasoning_is_read_to_its_end(
    scenario: ScenarioFactory,
) -> None:
    # Reasoning just short of the limit, then an answer, then more reasoning
    # than the limit: once the answer began, nothing is cut.
    almost = _LIMIT // _THOUGHT_TOKENS - 2
    body = _Body(
        [*_reasoning(almost), _text("the answer"), *_reasoning(_RUNAWAY_CHUNKS)],
        finish="stop",
        completion_tokens=7000,
    )
    run = await _run_over_http(scenario, body)

    assert body.sent == len(body.events)
    assert not _retries(run["events"])
    assert _answer_text(run["engine"]) == "the answer"


async def test_a_message_that_calls_a_tool_after_reasoning_is_read_to_its_end(
    scenario: ScenarioFactory,
) -> None:
    almost = _LIMIT // _THOUGHT_TOKENS - 2
    note = ScriptedTool(tool_name="Note", description="record a note")
    body = _Body(
        [*_reasoning(almost), _call("Note", {"v": "1"}), *_reasoning(_RUNAWAY_CHUNKS)],
        finish="tool_calls",
        completion_tokens=7000,
    )
    run = await _run_over_http(scenario, body, _answer(), tools=[note])

    assert body.sent == len(body.events)
    assert note.invocations == [{"v": "1"}]
    assert not _retries(run["events"])


async def test_whitespace_answer_text_stands_the_watch_down(scenario: ScenarioFactory) -> None:
    # Whatever text the model starts its answer with, the answer has begun.
    body = _Body(
        [_text("\n\n"), *_reasoning(_RUNAWAY_CHUNKS), _text("ok")],
        finish="stop",
        completion_tokens=7000,
    )
    run = await _run_over_http(scenario, body)

    assert body.sent == len(body.events)
    assert not _retries(run["events"])


async def test_reasoning_that_ends_in_the_servers_finish_chunk_is_read_not_cut(
    scenario: ScenarioFactory,
) -> None:
    # The chunk after the one that reached the limit carries the last of the
    # reasoning and the server's finish reason. The message is over: cutting it
    # would only replace the server's ending with the loop's, so it is read to
    # its end and recovered as it is with the watch off.
    final = {"choices": [{"delta": {"reasoning_content": " end."}, "finish_reason": "stop"}]}
    body = _Body([_oversized_reasoning(), final], finish="stop", completion_tokens=4200)
    run = await _run_over_http(scenario, body, _answer("retry"))
    body_off = _Body([_oversized_reasoning(), final], finish="stop", completion_tokens=4200)
    off = await _run_over_http(scenario, body_off, _answer("retry"), ratio=0)

    assert body.sent == len(body.events)
    assert not _retries(run["events"])
    assert _recoveries(run["events"]) == _recoveries(off["events"])
    first = _hook_payloads(run, HookEvent.response_received)[0]
    assert "stream_cut" not in first
    assert first["finish_reason"] == "stop"
    assert [s.estimated for s in run["ledger"].settled] == [s.estimated for s in off["ledger"].settled]
    assert _answer_text(run["engine"]) == _answer_text(off["engine"])


def _comparable(events: Sequence[TurnEvent]) -> list[tuple[str, str]]:
    return [
        (event.type.value, json.dumps(_without_volatile(event.payload), sort_keys=True, default=str))
        for event in events
    ]


_VOLATILE_KEYS = frozenset({"ts", "timestamp", "duration_ms", "elapsed_ms", "latency_ms", "server_ts_ms"})


def _without_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_volatile(v) for k, v in value.items() if k not in _VOLATILE_KEYS}
    if isinstance(value, list):
        return [_without_volatile(v) for v in value]
    return value


async def test_zero_reads_every_stream_to_its_end_as_before(
    scenario: ScenarioFactory, caplog: pytest.LogCaptureFixture
) -> None:
    off = _runaway()
    run_off = await _run_over_http(scenario, off, _answer(), ratio=0)
    # A limit the message never reaches is read the same way: watched, never
    # cut, and indistinguishable from the setting off.
    far = _runaway()
    run_far = await _run_over_http(scenario, far, _answer(), ratio=0.99)

    # Read to its end, then recovered at the server's own length finish, as
    # before the setting existed: the nudge included, and no cut mark.
    assert off.sent == far.sent == len(off.events)
    retries = _retries(run_off["events"])
    assert [e.payload["changed"] for e in retries] == ["reasoning_effort=low"]
    assert "stream_cut_reason" not in retries[0].payload
    assert len(_nudges(run_off["engine"])) == 1
    for _hook, payload in run_off["hooks"]:
        assert "stream_cut" not in payload and "stream_cut_reason" not in payload
    assert run_off["server"].bodies() == run_far["server"].bodies()
    assert _comparable(run_off["events"]) == _comparable(run_far["events"])
    assert run_off["hooks"] == run_far["hooks"]
    # Settled at what the server reported, not at an estimate.
    assert run_off["ledger"].settled[0].estimated is False
    assert run_off["ledger"].settled[0].finish_reason is None
    assert run_off["ledger"].settled[0].usage["output_tokens"] == 8192
    assert "DIAG query.reasoning_only_stream" not in caplog.text


async def test_seen_by_a_client_a_watch_cut_is_a_cut_at_the_cap(scenario: ScenarioFactory) -> None:
    cut = await _run_over_http(scenario, _runaway(), _answer())
    cap = await _run_over_http(scenario, _runaway(), _answer(), ratio=0)

    def shape(events: Sequence[TurnEvent]) -> list[str]:
        out: list[str] = []
        for event in events:
            name = event.type.value
            if event.type is EventType.CONTENT_BLOCK_DELTA and out and out[-1] == name:
                continue
            out.append(name)
        return out

    # The same events in the same order: the thinking block is opened and
    # closed, the retry announced, the next message opened. Only how many
    # reasoning deltas went out differs.
    assert shape(cut["events"]) == shape(cap["events"])


async def test_both_watches_on_one_stream_the_tool_call_cut_wins_once_a_call_begins(
    scenario: ScenarioFactory,
) -> None:
    # Some reasoning, then more calls than run, then reasoning past the
    # limit: the first call stands the reasoning watch down, and the
    # tool-call cut is what stops the stream.
    note = ScriptedTool(tool_name="Note", description="record a note")
    body = _Body(
        [
            *_reasoning(5),
            *(_call("Note", {"v": str(i)}, index=i) for i in range(5)),
            *_reasoning(_RUNAWAY_CHUNKS),
        ],
        finish="tool_calls",
        completion_tokens=7000,
    )
    run = await _run_over_http(
        scenario, body, _answer(), tools=[note], max_tool_calls_per_turn=2
    )

    assert body.closed
    assert body.sent < len(body.events)
    assert note.invocations == [{"v": "0"}, {"v": "1"}]
    assert not _retries(run["events"])
    first = _hook_payloads(run, HookEvent.response_received)[0]
    assert first["stream_cut"] is True
    assert "stream_cut_reason" not in first
    assert run["ledger"].settled[0].finish_reason == "tool_use"


async def test_both_watches_on_one_stream_a_runaway_is_cut_by_the_reasoning_watch(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    runaway = _runaway()
    run = await _run_over_http(
        scenario, runaway, _answer(), tools=[note], max_tool_calls_per_turn=2
    )

    assert runaway.sent == _CUT_AT
    assert [e.payload["stream_cut_reason"] for e in _retries(run["events"])] == [
        STREAM_CUT_REASONING_ONLY
    ]
    assert not note.invocations


# ---------------------------------------------------------------------------
# Which messages are watched
# ---------------------------------------------------------------------------


def _request(*, thinking: bool = True, max_tokens: int = 8192) -> LLMRequest:
    return LLMRequest(
        model="m",
        messages=[Message(role=MessageRole.user, content_blocks=[TextBlock(text="go")])],
        max_tokens=max_tokens,
        extra={"enable_thinking": thinking},
    )


def _engine(scenario: ScenarioFactory, *, effort: str = "high", **rc: Any) -> Any:
    values: dict[str, Any] = {"model_context_window": 200_000, "reasoning_only_stream_cut_ratio": _RATIO}
    values.update(rc)
    config: dict[str, Any] = {}
    if "run_mode" in values:
        config["run_mode"] = values.pop("run_mode")
    engine = scenario(rc=default_rc(**values), **config).engine
    engine.apply_live_controls(thinking_enabled=True, reasoning_effort=effort)
    return engine


def test_a_message_the_recovery_would_retry_is_watched(scenario: ScenarioFactory) -> None:
    assert _query._ReasoningOnlyWatch.for_stream(_engine(scenario), _request()) is not None
    # Effort already low: the first retry turns thinking off instead.
    assert _query._ReasoningOnlyWatch.for_stream(_engine(scenario, effort="low"), _request()) is not None


@pytest.mark.parametrize(
    ("case", "rc", "request_kwargs", "effort"),
    [
        ("setting off", {"reasoning_only_stream_cut_ratio": 0}, {}, "high"),
        (
            "the ratio of this cap is no token",
            {"reasoning_only_stream_cut_ratio": 0.001},
            {"max_tokens": 999},
            "high",
        ),
        ("thinking off for the request", {}, {"thinking": False}, "high"),
        ("no retries", {"reasoning_length_cut_retries": 0}, {}, "high"),
        (
            "nothing left to change",
            {"reasoning_length_cut_disable_thinking": False},
            {},
            "low",
        ),
        ("deep mode at low effort", {"run_mode": "deep"}, {}, "low"),
        # Deep mode is where long reasoning is asked for, whatever the effort.
        ("deep mode at high effort", {"run_mode": "deep"}, {}, "high"),
        ("deep mode at medium effort", {"run_mode": "deep"}, {}, "medium"),
    ],
)
def test_a_message_the_recovery_would_not_retry_is_not_watched(
    scenario: ScenarioFactory,
    case: str,
    rc: dict[str, Any],
    request_kwargs: dict[str, Any],
    effort: str,
) -> None:
    engine = _engine(scenario, effort=effort, **rc)
    assert _query._ReasoningOnlyWatch.for_stream(engine, _request(**request_kwargs)) is None, case


@pytest.mark.parametrize(
    ("ratio", "max_tokens", "limit"),
    [
        (0.375, 8_192, 3_072),
        (0.375, 64_000, 24_000),
        (0.5, 1_001, 500),
        (_RATIO, _MAX_TOKENS, _LIMIT),
    ],
)
def test_the_limit_is_the_ratio_of_the_request_cap_rounded_down(
    scenario: ScenarioFactory, ratio: float, max_tokens: int, limit: int
) -> None:
    engine = _engine(scenario, reasoning_only_stream_cut_ratio=ratio)
    watch = _query._ReasoningOnlyWatch.for_stream(engine, _request(max_tokens=max_tokens))
    assert watch is not None
    assert watch._limit == limit


@pytest.mark.parametrize("ratio", [-0.1, 1.0, 1.5])
def test_a_ratio_outside_zero_to_one_is_refused(ratio: float) -> None:
    with pytest.raises(ValueError, match="reasoning_only_stream_cut_ratio"):
        default_rc(reasoning_only_stream_cut_ratio=ratio)


def test_a_long_stream_is_estimated_a_handful_of_times(
    scenario: ScenarioFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine(scenario, reasoning_only_stream_cut_ratio=0.375)
    watch = _query._ReasoningOnlyWatch.for_stream(engine, _request())
    assert watch is not None
    estimated: list[int] = []
    real = _query._estimate_tokens

    def counting(text: str, rc: Any) -> int:
        estimated.append(len(text))
        return real(text, rc)

    monkeypatch.setattr(_query, "_estimate_tokens", counting)
    deltas = 0
    while not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="word ")):
        deltas += 1
    reasoned = 5 * (deltas + 1)
    # Thousands of deltas, a few dozen estimates at most, never per delta and
    # never quadratic in the text.
    assert deltas > 2_000
    assert len(estimated) <= 32
    assert sum(estimated) <= 25 * reasoned


def test_a_spent_retry_ladder_is_not_watched(scenario: ScenarioFactory) -> None:
    engine = _engine(scenario)
    engine._reasoning_length_cut_count = engine.config.rc.reasoning_length_cut_retries
    assert _query._ReasoningOnlyWatch.for_stream(engine, _request()) is None


def test_a_forced_terminal_call_is_not_watched(scenario: ScenarioFactory) -> None:
    engine = _engine(scenario)
    _forced_terminal.arm(engine)
    _forced_terminal.set_request_mode(engine, _forced_terminal.MODE_TERMINAL)
    assert _query._ReasoningOnlyWatch.for_stream(engine, _request()) is None


@pytest.mark.parametrize(
    "fragment",
    [
        "plain latin reasoning about the question at hand ",
        "рассуждение о вопросе на русском языке ",  # noqa: RUF001
        '{"key": [1, 2, 3], "other": {"a": null}} ',
    ],
)
def test_the_cut_comes_exactly_when_the_estimate_reaches_the_limit(
    scenario: ScenarioFactory, fragment: str
) -> None:
    engine = _engine(scenario)
    rc = engine.config.rc
    watch = _query._ReasoningOnlyWatch(engine, 200, _MAX_TOKENS)
    seen: list[str] = []
    reached_at: int | None = None
    for _ in range(10_000):
        delta = ProviderDelta(kind=ProviderDeltaKind.thinking, content=fragment)
        if watch.stops_at(delta):
            break
        seen.append(fragment)
        if watch.reached and reached_at is None:
            reached_at = len(seen)
    else:
        pytest.fail("the watch never stopped the stream")
    # The fragment that reaches the limit is read, not one early and not one
    # late; the next one stops the stream and is left unread.
    assert reached_at == len(seen)
    assert estimate_tokens("".join(seen[:-1]), rc) < 200
    assert estimate_tokens("".join(seen), rc) >= 200
    assert watch.cut
    assert watch.unread == fragment


@pytest.mark.parametrize(
    "answer",
    [
        ProviderDelta(kind=ProviderDeltaKind.text, content="the answer"),
        ProviderDelta(kind=ProviderDeltaKind.tool_use_start, tool_call_id="c0", tool_name="Note"),
    ],
)
def test_an_answer_after_the_limit_is_reached_stands_the_watch_down(
    scenario: ScenarioFactory, answer: ProviderDelta
) -> None:
    watch = _query._ReasoningOnlyWatch(_engine(scenario), 5, _MAX_TOKENS)
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="x" * 400))
    assert watch.reached
    assert not watch.stops_at(answer)
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="more"))
    assert watch.answering
    assert not watch.cut


def test_reasoning_that_ends_in_the_answer_chunk_stands_the_watch_down(
    scenario: ScenarioFactory,
) -> None:
    watch = _query._ReasoningOnlyWatch(_engine(scenario), 5, _MAX_TOKENS)
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="x" * 400))
    assert watch.reached
    assert not watch.stops_at(
        ProviderDelta(kind=ProviderDeltaKind.thinking, content=" done.", answer_follows=True)
    )
    assert watch.answering
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="more"))
    assert not watch.cut
    assert watch.unread == ""


def test_frames_without_content_neither_count_nor_answer(scenario: ScenarioFactory) -> None:
    watch = _query._ReasoningOnlyWatch(_engine(scenario), 5, _MAX_TOKENS)
    for delta in (
        ProviderDelta(kind=ProviderDeltaKind.text, content=""),
        ProviderDelta(kind=ProviderDeltaKind.thinking, content=""),
        ProviderDelta(kind=ProviderDeltaKind.progress),
    ):
        assert not watch.stops_at(delta)
    assert not watch.answering
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="x" * 400))
    assert watch.reached
    assert not watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.progress))
    assert watch.stops_at(ProviderDelta(kind=ProviderDeltaKind.thinking, content="y"))


class _NoticeKeepingLLM:
    """A provider that reasons until closed and keeps the notice it is closed with."""

    def __init__(self) -> None:
        self.notices: list[StreamCutNotice | None] = []
        self.calls = 0

    async def stream_with_tools(self, request: LLMRequest) -> AsyncIterator[ProviderDelta]:
        self.calls += 1
        if self.calls > 1:
            yield ProviderDelta(kind=ProviderDeltaKind.text, content="done")
            yield ProviderDelta(kind=ProviderDeltaKind.finish, finish_reason="stop")
            return
        try:
            for _ in range(_RUNAWAY_CHUNKS):
                yield ProviderDelta(kind=ProviderDeltaKind.thinking, content=_THOUGHT)
            yield ProviderDelta(kind=ProviderDeltaKind.finish, finish_reason="length")
        except GeneratorExit:
            self.notices.append(stream_cut_notice())
            raise


async def test_the_provider_is_told_the_cut_message_finishes_as_a_length_cut(
    scenario: ScenarioFactory,
) -> None:
    llm = _NoticeKeepingLLM()
    run = scenario(
        rc=default_rc(model_context_window=200_000, reasoning_only_stream_cut_ratio=_RATIO),
        llm_provider=llm,
    )
    run.engine.apply_live_controls(thinking_enabled=True, reasoning_effort="high")
    [
        event
        async for event in run.engine.run(
            Message(role=MessageRole.user, content_blocks=[TextBlock(text="go")])
        )
    ]

    (notice,) = llm.notices
    assert notice is not None
    assert notice.finish_reason == "length"
    assert llm.calls == 2
