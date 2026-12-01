"""One model message may ask for only so many tool calls.

A model can emit a runaway batch — the same search a thousand times in one
message — and every call of it would run. The calls past the cap are each
answered with an error instead, so the transcript stays paired and the run
carries on.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from protocore.contracts.llm import LLMStreamEvent, LLMStreamIdleError
from protocore.contracts.middleware import RegistrationKind
from protocore.contracts.types import (
    SYNTHETIC_RECOVERY_MAX_OUTPUT_CONTINUE,
    SYNTHETIC_RECOVERY_METADATA_KEY,
    SYNTHETIC_RECOVERY_TRUNCATION_CONTINUE,
    HookEvent,
    ToolCall,
)
from protocore.hooks import HookManager
from protocore.runtime import query as _query
from protocore.runtime.events import EventType
from protocore.runtime.live_control import new_queued_prompt
from protocore.tests_support.adapters import InMemoryLLMProvider

from .conftest import ScenarioFactory, ScriptedTool, classified, default_rc


@pytest.fixture(params=[True, False], ids=["cut-on", "cut-off"])
def cut_on(request: pytest.FixtureRequest) -> bool:
    """Every scenario here runs twice: with the stream cut on (the default) and off.

    A message that runs past its limit is not read to the end with the cut on,
    so the calls after the first refused one are never in it; what ran must be
    the same either way. Where a test pins what the reader sees of the unread
    calls, it says so for each setting.
    """
    return bool(request.param)


@pytest.fixture
def scenario(scenario: ScenarioFactory, cut_on: bool) -> ScenarioFactory:
    def build(**overrides: Any) -> Any:
        rc = overrides.pop("rc", None) or default_rc()
        return scenario(
            rc=rc.model_copy(update={"stream_tool_call_cut_enabled": cut_on}), **overrides
        )

    return build


def _closed_or_cut(run: Any, *, cut_on: bool) -> bool:
    """A fan-out past its limit: closed after the output cap cut it, or not read to the end."""
    closed = "tool_call_fan_out_closed" in run.state_reasons()
    cut = bool(run.events_of(EventType.TOOL_CALL_STREAM_CUT))
    return (cut and not closed) if cut_on else (closed and not cut)


def _kept(ids: Sequence[str], *, room: int, cut_on: bool) -> list[str]:
    """The calls a message past its room keeps: all of them, or with the cut on
    the room and the one past it, whose refusal the model reads."""
    return list(ids[: room + 1]) if cut_on else list(ids)


async def test_calls_past_the_per_message_cap_are_answered_but_not_run(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2))
    run.llm.queue_multi_tool_call_response(
        tool_calls=[(f"n-{i}", "Note", {"v": str(i)}) for i in range(5)]
    )
    run.llm.queue_response(text="done")
    await run.run("note five things")

    assert note.invocations == [{"v": "0"}, {"v": "1"}]
    results = run.tool_results()
    answered = _kept([f"n-{i}" for i in range(5)], room=2, cut_on=cut_on)
    assert [result.tool_call_id for result in results] == answered
    assert [result.is_error for result in results] == [False, False] + [True] * (len(answered) - 2)
    assert results[-1].content == "Not run: per-message tool call limit (2) reached."
    # Every call is paired, so the next request went out and the run finished.
    assert len(run.requests) == 2
    assert run.history_texts()[-1] == "done"


# ---------------------------------------------------------------------------
# One admission, asked by every entry into dispatch
# ---------------------------------------------------------------------------
#
# A message the output cap cut used to dispatch every complete call it held
# through a recovery that never asked the per-message limit, nor the run's
# remaining tool-call budget. The cumulative budget is read at the top of the
# loop only, so a hundred-odd calls could run before it was read again.


def _fan_out(
    calls: Sequence[tuple[str, str, dict[str, Any]]],
    *,
    cut: tuple[str, str, dict[str, Any]] | None = None,
    stop_reason: str = "length",
) -> list[LLMStreamEvent]:
    """One assistant message of tool calls and nothing else; ``cut`` ends it cut."""
    events = [LLMStreamEvent(name="message_start", payload={})]
    everything = [(*call, False) for call in calls]
    if cut is not None:
        everything.append((*cut, True))
    for call_id, tool_name, arguments, truncated in everything:
        events.extend(
            [
                LLMStreamEvent(
                    name="tool_use_start",
                    payload={"tool_call_id": call_id, "tool_name": tool_name},
                ),
                LLMStreamEvent(
                    name="tool_use_stop",
                    payload={
                        "tool_call_id": call_id,
                        "final_input": arguments,
                        "truncated_by_output_cap": truncated and stop_reason == "length",
                        "args_partial_truncated": truncated,
                    },
                ),
            ]
        )
    events.append(LLMStreamEvent(name="message_stop", payload={"stop_reason": stop_reason}))
    return events


def _notes(prefix: str, count: int) -> list[tuple[str, str, dict[str, Any]]]:
    return [(f"{prefix}-{i}", "Note", {"v": str(i)}) for i in range(count)]


#: A result with some weight to it: what a real tool hands back is not "ok".
_RESULT = "y" * 200


def _error_kinds(run: Any) -> dict[str, str]:
    """Each refused or failed call's error kind, from what the reader saw."""
    return {
        str(evt.payload["tool_call_id"]): str(evt.payload.get("error", {}).get("kind", ""))
        for evt in run.events_of(EventType.TOOL_RESULT)
        if evt.payload.get("is_error")
    }


async def test_a_length_cut_fan_out_obeys_the_per_message_cap(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=4))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 30), cut=("n-cut", "Note", {}))
    )
    run.llm.queue_response(text="done")

    await run.run("note everything")

    assert note.invocations == [{"v": str(i)} for i in range(4)]
    results = run.tool_results()
    answered = _kept([f"n-{i}" for i in range(30)] + ["n-cut"], room=4, cut_on=cut_on)
    assert [r.tool_call_id for r in results] == answered
    kinds = _error_kinds(run)
    assert {kinds[i] for i in answered[4:] if i != "n-cut"} == {"tool_call_cap"}
    # Read to its end, the message holds the call the output cap cut; with the
    # cut on the stream stopped long before the model got to it.
    assert kinds.get("n-cut") == (None if cut_on else "tool_call_truncated")
    assert "per-message tool call limit (4)" in results[4].content
    # Every call is answered, so the next request went out and the run ended.
    assert len(run.requests) == 2
    assert run.history_texts()[-1] == "done"


async def test_a_stop_cut_fan_out_obeys_the_per_message_cap(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    """The recovery for a call cut under an ordinary finish is held to it too."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=4))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 9), cut=("n-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_response(text="done")

    await run.run("note everything")

    assert note.invocations == [{"v": str(i)} for i in range(4)]
    kinds = _error_kinds(run)
    answered = _kept([f"n-{i}" for i in range(9)] + ["n-cut"], room=4, cut_on=cut_on)
    assert {kinds[i] for i in answered[4:] if i != "n-cut"} == {"tool_call_cap"}
    assert kinds.get("n-cut") == (None if cut_on else "tool_call_truncated")
    # The cut call is taught first, the siblings are answered after it.
    assert sorted(r.tool_call_id for r in run.tool_results()) == sorted(answered)
    assert run.history_texts()[-1] == "done"


async def test_a_batch_is_trimmed_to_what_the_run_budget_has_left(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note], rc=default_rc(leader_tool_call_soft_cap=5, max_tool_calls_per_turn=24)
    )
    for i in range(3):
        run.llm.queue_multi_tool_call_response(tool_calls=[(f"e-{i}", "Note", {"v": f"e{i}"})])
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 6))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert [call["v"] for call in note.invocations] == ["e0", "e1", "e2", "0", "1"]
    assert run.engine._tool_call_ledger_seq == 5
    refused = [r for r in run.tool_results() if r.tool_call_id.startswith("b-")][2:]
    assert [r.tool_call_id for r in refused] == _kept(
        ["b-2", "b-3", "b-4", "b-5"], room=0, cut_on=cut_on
    )
    assert all(
        r.is_error and r.content == "Not run: tool-call budget for this run is spent."
        for r in refused
    )
    # Not the tool failing: the error streak never saw them.
    assert run.engine.run_state.consecutive_error is None
    # The wind-down starts with the message that follows.
    assert "soft_stop_notified" in run.state_reasons()
    assert run.advertised_tool_names(len(run.requests) - 1) == []
    assert run.history_texts()[-1] == "done"


async def test_a_parallel_batch_is_trimmed_to_the_budget_left(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    live = {"now": 0, "peak": 0}

    @dataclass
    class _Probe(ScriptedTool):
        is_concurrent_safe: bool = True

        async def invoke(self, context: Any, arguments: dict[str, Any]) -> Any:
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            await asyncio.sleep(0.02)
            live["now"] -= 1
            return await super().invoke(context, arguments)

    read = _Probe(tool_name="Read", description="read")
    run = scenario(
        tools=[read],
        rc=default_rc(
            leader_tool_call_soft_cap=5,
            parallel_read_tools_enabled=True,
            parallel_read_tools_max_fanout=0,
        ),
    )
    for i in range(2):
        run.llm.queue_multi_tool_call_response(tool_calls=[(f"e-{i}", "Read", {"v": f"e{i}"})])
    run.llm.queue_multi_tool_call_response(
        tool_calls=[(f"p-{i}", "Read", {"v": str(i)}) for i in range(10)]
    )
    run.llm.queue_response(text="done")

    await run.run("read")

    # Three of the five were left, so no more than three ran at once, and the
    # results are filed in the order the model asked.
    assert live["peak"] == 3
    assert sorted(call["v"] for call in read.invocations[2:]) == ["0", "1", "2"]
    batch = [r for r in run.tool_results() if r.tool_call_id.startswith("p-")]
    answered = _kept([f"p-{i}" for i in range(10)], room=3, cut_on=cut_on)
    assert [r.tool_call_id for r in batch] == answered
    assert [r.is_error for r in batch] == [False] * 3 + [True] * (len(answered) - 3)
    assert run.engine._tool_call_ledger_seq == 5


def _with_prose(stream: list[LLMStreamEvent], text: str) -> list[LLMStreamEvent]:
    """The same message with ``text`` ahead of its calls."""
    stream[1:1] = [
        LLMStreamEvent(name="content_block_start", payload={"kind": "text"}),
        LLMStreamEvent(name="content_block_delta", payload={"text": text}),
        LLMStreamEvent(name="content_block_stop", payload={}),
    ]
    return stream


async def test_the_budget_is_counted_across_recoveries_of_the_same_message(
    scenario: ScenarioFactory,
) -> None:
    """A message with prose is resumed, and the resume spends what is left."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=6, max_tool_calls_per_turn=24),
    )
    for round_index in range(2):
        run.llm.queue_scripted_stream(
            _with_prose(
                _fan_out(_notes(f"r{round_index}", 5), cut=(f"r{round_index}-cut", "Note", {})),
                "next pages",
            )
        )
    run.llm.queue_response(text="done")

    await run.run("note everything")

    # The first round was a recovery: prose to carry on from, five calls run.
    first = [r for r in run.tool_results() if r.tool_call_id.startswith("r0-")]
    assert [r.is_error for r in first] == [False] * 5
    # The second round found one call left in the run's budget, not a new one.
    second = [r for r in run.tool_results() if r.tool_call_id.startswith("r1-")]
    assert [r.is_error for r in second] == [False] + [True] * 5
    assert len(note.invocations) == 6
    assert run.engine._tool_call_ledger_seq == 6
    # One resume prompt was filed — the first round — and none after the
    # second, which the refusals closed.
    resumes = [
        message
        for message in run.engine.history_snapshot()
        if message.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY)
        in (SYNTHETIC_RECOVERY_MAX_OUTPUT_CONTINUE, SYNTHETIC_RECOVERY_TRUNCATION_CONTINUE)
    ]
    assert len(resumes) == 1
    # A message whose budget refused calls is closed, not resumed again.
    assert "tool_call_fan_out_closed" in run.state_reasons()
    assert "soft_stop_notified" in run.state_reasons()
    assert run.history_texts()[-1] == "done"


async def test_a_cut_fan_out_is_closed_as_a_message_not_resumed(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 3), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note everything")

    recovery_prompts = [
        message
        for message in run.engine.history_snapshot()
        if message.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY)
        in (SYNTHETIC_RECOVERY_MAX_OUTPUT_CONTINUE, SYNTHETIC_RECOVERY_TRUNCATION_CONTINUE)
    ]
    assert recovery_prompts == []
    assert run.engine._max_output_recovery_count == 0
    assert "tool_call_fan_out_closed" in run.state_reasons()
    # The second request opened a message of its own, after the turn start
    # that reads the run's bounds, rather than re-streaming the first.
    assert len(run.events_of(EventType.MESSAGE_START)) == 2
    cut = [r for r in run.tool_results() if r.tool_call_id == "n-cut"]
    assert len(cut) == 1
    assert cut[0].content == (
        "Not run: Note was cut off by the output limit after 3 complete tool "
        "calls in this message. Make fewer calls per message."
    )


async def test_a_cut_message_with_prose_is_still_resumed(
    scenario: ScenarioFactory,
) -> None:
    """Regression: only a message of nothing but calls closes instead."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2))
    stream = _fan_out(_notes("n", 2), cut=("n-cut", "Note", {}))
    stream[1:1] = [
        LLMStreamEvent(name="content_block_start", payload={"kind": "text"}),
        LLMStreamEvent(name="content_block_delta", payload={"text": "noting"}),
        LLMStreamEvent(name="content_block_stop", payload={}),
    ]
    run.llm.queue_scripted_stream(stream)
    run.llm.queue_response(text="done")

    await run.run("note")

    assert run.engine._max_output_recovery_count == 1
    assert "tool_call_fan_out_closed" not in run.state_reasons()
    assert len(run.events_of(EventType.MESSAGE_START)) == 1


async def test_a_call_to_the_terminal_tool_is_admitted_during_the_wind_down(
    scenario: ScenarioFactory,
) -> None:
    """Regression: a spent budget must not refuse the one call it still allows."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = ScriptedTool(tool_name="Finalize", description="finish")
    run = scenario(
        tools=[note, finish],
        rc=default_rc(leader_tool_call_soft_cap=1),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    run.llm.queue_response(text="the answer")
    run.llm.queue_multi_tool_call_response(tool_calls=[("f-0", "Finalize", {"v": "x"})])
    run.llm.queue_response(text="done")

    await run.run("note")

    assert note.invocations == [{"v": "0"}]
    assert finish.invocations == [{"v": "x"}]
    assert all(r.tool_call_id != "f-0" or not r.is_error for r in run.tool_results())


async def test_with_the_wind_down_off_the_budget_trims_nothing(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=2, soft_stop_enabled=False),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("n", 6))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(note.invocations) == 6
    assert not any(r.is_error for r in run.tool_results())


# ---------------------------------------------------------------------------
# A closed fan-out leaves the loop by the way every message does
# ---------------------------------------------------------------------------


async def test_a_message_of_whitespace_and_calls_is_a_fan_out(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    """Whitespace ahead of the calls is not prose a resume could carry on from."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("n", 5), cut=("n-cut", "Note", {})), "\n\n")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    # Read to its end, the message is a fan-out the output cap cut and is
    # closed as one; with the cut on it is stopped at its first refused call.
    assert _closed_or_cut(run, cut_on=cut_on)
    assert run.engine._max_output_recovery_count == 0
    assert len(run.events_of(EventType.MESSAGE_START)) == 2
    assert len(note.invocations) == 3


async def test_a_message_with_prose_is_closed_when_the_budget_refused_its_calls(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    """Every sibling a resume asked for would be refused again, so none is made."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=6, max_tool_calls_per_turn=24),
    )
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("n", 30), cut=("n-cut", "Note", {})), "next pages")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(note.invocations) == 6
    assert _closed_or_cut(run, cut_on=cut_on)
    assert "soft_stop_notified" in run.state_reasons()
    resumes = [
        message
        for message in run.engine.history_snapshot()
        if message.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY)
    ]
    assert resumes == []
    assert len(run.events_of(EventType.MESSAGE_START)) == 2
    assert run.history_texts()[-1] == "done"


async def test_a_closed_fan_out_ends_through_the_shared_end_of_message(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    """The message that appended the most is compacted before the next request."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=12, max_tool_calls_per_turn=24),
    )
    for i in range(5):
        run.llm.queue_multi_tool_call_response(tool_calls=[(f"e-{i}", "Note", {"v": f"e{i}"})])
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 127), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    reasons = run.state_reasons()
    assert _closed_or_cut(run, cut_on=cut_on)
    if not cut_on:
        # A hundred and twenty-eight results are what fill the window; the
        # cut message holds eight.
        assert any(
            reason.startswith("compaction_triggered:proactive_per_iteration") for reason in reasons
        )
    # Exactly one message_stop per message: the closed one does not add a second.
    stops = [evt.payload.get("stop_reason") for evt in run.events_of(EventType.MESSAGE_STOP)]
    assert stops.count("tool_use") == 6
    assert run.history_texts()[-1] == "done"


async def test_a_closed_fan_out_lets_a_queued_steer_in_before_the_next_message(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, steer_follow_up_enabled=True),
    )
    run.engine._steer_queue.append(new_queued_prompt("steer", "look left").to_dict())
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 3), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(run.requests) == 2
    assert not any("look left" in text for text in run.request_texts(0))
    assert any("look left" in text for text in run.request_texts(1))
    assert run.engine._steer_queue == []


async def test_a_call_cut_under_an_ordinary_finish_lets_a_queued_steer_in(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, steer_follow_up_enabled=True),
    )
    run.engine._steer_queue.append(new_queued_prompt("steer", "look left").to_dict())
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 2), cut=("n-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert any("look left" in text for text in run.request_texts(1))
    assert run.engine._steer_queue == []


# ---------------------------------------------------------------------------
# The replay of a 128-call length cut
# ---------------------------------------------------------------------------


async def test_a_128_call_length_cut_runs_at_most_the_budget_and_does_not_blow_the_window(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note", content=_RESULT)
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=12, max_tool_calls_per_turn=24),
    )
    for i in range(5):
        run.llm.queue_multi_tool_call_response(tool_calls=[(f"e-{i}", "Note", {"v": f"e{i}"})])
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 127), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    # Five earlier calls and a budget of twelve leave seven for the fan-out.
    assert len(note.invocations) == 12
    assert run.engine._tool_call_ledger_seq == 12
    batch = [r for r in run.tool_results() if r.tool_call_id.startswith("n-")]
    answered = _kept([f"n-{i}" for i in range(127)] + ["n-cut"], room=7, cut_on=cut_on)
    assert [r.tool_call_id for r in batch] == answered
    kinds = _error_kinds(run)
    assert [kinds.get(f"n-{i}") for i in range(7)] == [None] * 7
    refused = [i for i in answered[7:] if i != "n-cut"]
    assert {kinds[i] for i in refused} == {"tool_call_cap"}
    assert kinds.get("n-cut") == (None if cut_on else "tool_call_truncated")
    # What the model reads for 120 refusals is a line each, not a paragraph.
    refused_chars = sum(len(r.content) for r in batch[7 : 7 + len(refused)])
    assert refused_chars < len(refused) * 60
    # English only, in every default a tenant has not overridden.
    assert "".join(r.content for r in batch).isascii()
    reasons = run.state_reasons()
    assert "soft_stop_tools_withdrawn" in reasons
    if not cut_on:
        assert any(reason.startswith("compaction_triggered:proactive") for reason in reasons)
    assert not any("reactive" in reason for reason in reasons)
    assert run.history_texts()[-1] == "done"
    # Telemetry: every refusal the budget made is in the run's refused tally.
    assert run.engine.refused_tool_calls_count == len(refused)
    # One stop per message: five single calls, the closed fan-out, the answer.
    stops = [evt.payload.get("stop_reason") for evt in run.events_of(EventType.MESSAGE_STOP)]
    assert stops[:6] == ["tool_use"] * 6
    assert len(stops) == len(run.events_of(EventType.MESSAGE_START)) == 7


async def test_the_turn_end_of_a_closed_fan_out_counts_its_calls(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    registry = HookManager()
    ends: list[dict[str, Any]] = []
    registry.register(
        HookEvent.turn_end,
        RegistrationKind.observe,
        lambda ctx: ends.append(dict(ctx.payload)),
        owner="audit",
    )
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(typed_hooks_enabled=True, max_tool_calls_per_turn=4),
        lifecycle_hooks=registry,
    )
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 9), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    if cut_on:
        # Stopped while the model was still writing: no finish was ever sent,
        # and the mark says the runtime ended the message.
        assert ends[0]["finish_reason"] == "tool_use"
        assert ends[0]["stream_cut"] is True
        assert ends[0]["tool_call_count"] == 5
    else:
        assert ends[0]["finish_reason"] == "length"
        assert "stream_cut" not in ends[0]
        assert ends[0]["tool_call_count"] == 10


# ---------------------------------------------------------------------------
# What the admission does not charge, and what it holds across streams
# ---------------------------------------------------------------------------


async def test_refused_calls_of_a_recovery_walk_are_not_charged_to_the_breaker(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    for stop_reason in ("length", "end_turn"):
        note = ScriptedTool(tool_name="Note", description="record a note")
        run = scenario(
            tools=[note],
            rc=default_rc(max_tool_calls_per_turn=3, max_consecutive_tool_errors=3),
        )
        run.llm.queue_scripted_stream(
            _fan_out(_notes("n", 12), cut=("n-cut", "Note", {}), stop_reason=stop_reason)
        )
        run.llm.queue_response(text="done")

        await run.run("note")

        assert len(note.invocations) == 3
        assert len(_error_kinds(run)) == (1 if cut_on else 10)
        assert run.engine.run_state.consecutive_error is None
        assert run.engine._circuit_broken_tools == set()
        assert run.engine._circuit_breaker_streak is None


async def test_the_per_message_limit_holds_across_the_streams_of_one_message(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    """A recovery that re-asks for the message spends what is left of its limit."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=4, soft_stop_enabled=False),
    )
    for round_index in range(2):
        run.llm.queue_scripted_stream(
            _with_prose(
                _fan_out(_notes(f"r{round_index}", 6), cut=(f"r{round_index}-cut", "Note", {})),
                "next pages",
            )
        )
    run.llm.queue_response(text="done")

    await run.run("note")

    if cut_on:
        # Cut at its first refused call, the first message never reaches the
        # call the output cap cuts, so nothing is resumed: the second message
        # is a new one with a limit of its own, and is cut the same way.
        assert len(note.invocations) == 8
        assert len(run.events_of(EventType.TOOL_CALL_STREAM_CUT)) == 2
        assert "tool_call_truncation_recovery" not in run.state_reasons()
        assert run.history_texts()[-1] == "done"
        return
    # The first stream ran four; the resume found none left, so every call it
    # asked for was refused and the message closed instead of resuming again.
    assert len(note.invocations) == 4
    later = [r for r in run.tool_results() if r.tool_call_id.startswith("r1-")]
    assert later and all(r.is_error for r in later)
    assert "tool_call_fan_out_closed" in run.state_reasons()
    assert run.history_texts()[-1] == "done"


async def test_the_per_message_limit_holds_across_a_call_cut_under_an_ordinary_finish(
    scenario: ScenarioFactory,
) -> None:
    """The re-ask after a cut call is the same message's fan-out, not a new one."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 3))
    run.llm.queue_response(text="done")

    await run.run("note")

    # Three ran in the cut message; the re-ask asked for the whole fan-out
    # again and found nothing left of the message's limit but the one call the
    # cut left unrun, which is its first.
    assert note.invocations == [{"v": "0"}, {"v": "1"}, {"v": "2"}, {"v": "0"}]
    kinds = _error_kinds(run)
    assert "b-0" not in kinds
    assert kinds["b-1"] == kinds["b-2"] == "tool_call_cap"
    # The message after the re-ask opens with a limit of its own.
    assert run.engine._message_calls_carried is False
    assert run.history_texts()[-1] == "done"


async def test_a_one_call_re_ask_of_a_cut_call_is_admitted(
    scenario: ScenarioFactory,
) -> None:
    """The cut call never ran, so asking for just it is not a fan-out."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("b-0", "Note", {"v": "b"})])
    run.llm.queue_response(text="done")

    await run.run("note")

    assert note.invocations == [{"v": "0"}, {"v": "1"}, {"v": "2"}, {"v": "b"}]
    assert _error_kinds(run).get("b-0") is None
    assert not any("per-message tool call limit" in r.content for r in run.tool_results())
    assert run.history_texts()[-1] == "done"


async def test_a_steer_that_comes_between_a_cut_and_its_re_ask_starts_a_limit_of_its_own(
    scenario: ScenarioFactory,
) -> None:
    """The model's answer to a steer is not charged to the fan-out it interrupted."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, steer_follow_up_enabled=True),
    )
    run.engine._steer_queue.append(
        new_queued_prompt("steer", "stop that, note x and y instead").to_dict()
    )
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 3), cut=("n-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(
        tool_calls=[("x", "Note", {"v": "x"}), ("y", "Note", {"v": "y"})]
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert any("note x and y" in text for text in run.request_texts(1))
    assert note.invocations[-2:] == [{"v": "x"}, {"v": "y"}]
    assert _error_kinds(run).get("x") is None
    assert _error_kinds(run).get("y") is None
    assert run.engine._message_calls_carried is False


async def test_a_cut_message_with_a_sibling_parked_for_approval_still_carries_its_count(
    scenario: ScenarioFactory,
) -> None:
    """The documented rule holds on the path that parks: the re-ask spends what is left."""
    from .conftest import require_approval

    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, approval_gate_web_enabled=True),
    )
    require_approval(run.hooks)
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )

    await run.run("note")

    assert run.engine.state.value == "awaiting"
    assert run.engine._message_calls_carried is True
    assert run.engine._message_calls_admitted == 3
    snapshot = run.engine.snapshot()
    assert snapshot["message_calls_carried"] is True
    assert snapshot["message_calls_admitted"] == 3


async def test_the_next_message_after_a_re_ask_has_a_limit_of_its_own(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 2), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 4))
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("c", 3))
    run.llm.queue_response(text="done")

    await run.run("note")

    # Two in the cut message, one left for its re-ask, then a fresh three.
    assert [call["v"] for call in note.invocations] == ["0", "1", "0", "0", "1", "2"]
    assert run.history_texts()[-1] == "done"


def test_the_admission_hands_back_a_copy_of_its_record(
    scenario: ScenarioFactory,
) -> None:
    run = scenario(rc=default_rc(max_tool_calls_per_turn=2))
    calls = [ToolCall(id=f"c-{i}", name="Note", arguments={}) for i in range(4)]

    refused = _query._admit_tool_calls(run.engine, calls)

    assert refused == {"c-2": "per_message", "c-3": "per_message"}
    assert refused is not run.engine._unadmitted_tool_calls
    refused.clear()
    assert set(run.engine._unadmitted_tool_calls) == {"c-2", "c-3"}


async def test_the_refusal_texts_are_run_constants_a_tenant_overrides(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            leader_tool_call_soft_cap=3,
            max_tool_calls_per_turn=2,
            tool_call_per_message_refusal_text="slow down, {limit} per message ({tool})",
            tool_call_budget_refusal_text="the {limit} calls are gone ({tool})",
            tool_call_fan_out_cut_text="cut {tool} after {count}",
        ),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("a", 3))
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 3))
    run.llm.queue_response(text="done")

    await run.run("note")

    contents = {r.tool_call_id: r.content for r in run.tool_results()}
    assert contents["a-2"] == "slow down, 2 per message (Note)"
    assert contents["b-1"] == "the 3 calls are gone (Note)"
    assert [call["v"] for call in note.invocations] == ["0", "1", "0"]


async def test_an_overridden_fan_out_cut_text_is_used_and_an_empty_one_restores_the_default(
    scenario: ScenarioFactory,
) -> None:
    for override, expected in (
        ("cut {tool} after {count}", "cut Note after 3"),
        (
            "   ",
            "Not run: Note was cut off by the output limit after 3 complete tool "
            "calls in this message. Make fewer calls per message.",
        ),
    ):
        note = ScriptedTool(tool_name="Note", description="record a note")
        run = scenario(
            tools=[note],
            rc=default_rc(max_tool_calls_per_turn=3, tool_call_fan_out_cut_text=override),
        )
        run.llm.queue_scripted_stream(_fan_out(_notes("n", 3), cut=("n-cut", "Note", {})))
        run.llm.queue_response(text="done")

        await run.run("note")

        cut = [r for r in run.tool_results() if r.tool_call_id == "n-cut"]
        assert [r.content for r in cut] == [expected]


# ---------------------------------------------------------------------------
# A call cut under an ordinary finish closes the message the same way
# ---------------------------------------------------------------------------


async def test_a_128_call_stop_cut_runs_at_most_the_budget_and_does_not_blow_the_window(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note", content=_RESULT)
    run = scenario(
        tools=[note],
        rc=default_rc(leader_tool_call_soft_cap=12, max_tool_calls_per_turn=24),
    )
    for i in range(5):
        run.llm.queue_multi_tool_call_response(tool_calls=[(f"e-{i}", "Note", {"v": f"e{i}"})])
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 127), cut=("n-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_response(text="final answer")

    await run.run("note")

    assert len(note.invocations) == 12
    assert run.engine._tool_call_ledger_seq == 12
    kinds = _error_kinds(run)
    answered = _kept([f"n-{i}" for i in range(127)] + ["n-cut"], room=7, cut_on=cut_on)
    refused = [i for i in answered[7:] if i != "n-cut"]
    assert {kinds[i] for i in refused} == {"tool_call_cap"}
    assert kinds.get("n-cut") == (None if cut_on else "tool_call_truncated")
    reasons = run.state_reasons()
    # The message ends where every message that made tool calls ends: it is
    # compacted before the next request, so the window is never exceeded.
    if not cut_on:
        assert any(
            reason.startswith("compaction_triggered:proactive_per_iteration") for reason in reasons
        )
    assert not any("reactive" in reason for reason in reasons)
    assert "soft_stop_tools_withdrawn" in reasons
    # One stop per message; the cut message did not add a second one of its own.
    stops = [evt.payload.get("stop_reason") for evt in run.events_of(EventType.MESSAGE_STOP)]
    assert stops.count("tool_use") == 6
    assert len(stops) == len(run.events_of(EventType.MESSAGE_START))
    assert run.engine.refused_tool_calls_count == len(refused)
    assert run.history_texts()[-1] == "final answer"


async def test_a_call_cut_under_an_ordinary_finish_is_not_a_recovery_turn_of_its_own(
    scenario: ScenarioFactory,
) -> None:
    """The cut call is taught and the next message opens at the top of the loop."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note])
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 2), cut=("n-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(note.invocations) == 2
    assert _error_kinds(run)["n-cut"] == "tool_call_truncated"
    stops = [evt.payload.get("stop_reason") for evt in run.events_of(EventType.MESSAGE_STOP)]
    assert stops == ["tool_use", "end_turn"]
    assert len(run.events_of(EventType.MESSAGE_START)) == 2
    assert run.history_texts()[-1] == "done"


async def test_the_message_count_is_persisted_for_the_re_ask_of_a_cut_call(
    scenario: ScenarioFactory,
) -> None:
    """A pod change between the cut and its re-ask keeps the message's limit."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    taken: list[tuple[int, bool]] = []
    original = run.engine.persist_snapshot

    async def spy() -> None:
        snapshot = run.engine.snapshot()
        taken.append(
            (int(snapshot["message_calls_admitted"]), bool(snapshot["message_calls_carried"]))
        )
        await original()

    run.engine.persist_snapshot = spy  # type: ignore[method-assign]
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    # Three were admitted, and the message that asks for it again carries them.
    assert (3, True) in taken

    # And the snapshot restores it.
    other = scenario(tools=[ScriptedTool(tool_name="Note")], rc=default_rc(max_tool_calls_per_turn=3))
    other.engine._message_calls_admitted = 3
    other.engine._message_calls_carried = True
    restored = scenario(tools=[ScriptedTool(tool_name="Note")], rc=default_rc(max_tool_calls_per_turn=3))
    await restored.engine.resume_from_snapshot(other.engine.snapshot())
    assert restored.engine._message_calls_admitted == 3
    assert restored.engine._message_calls_carried is True


# ---------------------------------------------------------------------------
# A message whose calls cannot run is closed, whatever prose it had
# ---------------------------------------------------------------------------


async def test_a_run_of_cut_messages_with_prose_winds_down_instead_of_exhausting_recovery(
    scenario: ScenarioFactory,
) -> None:
    """Once the wind-down is in force, a cut fan-out with prose is closed too.

    The budget rule stops applying when the wind-down arms, since nothing is
    refused for the budget after that; every sibling is refused because its tool
    was withdrawn, and a resume would ask for them again.
    """
    for window in (4096, 16384):
        note = ScriptedTool(tool_name="Note", description="record a note")
        run = scenario(
            tools=[note],
            rc=default_rc(
                max_tool_calls_per_turn=24,
                leader_tool_call_soft_cap=6,
                model_context_window=window,
            ),
        )
        for r in range(5):
            run.llm.queue_scripted_stream(
                _with_prose(
                    _fan_out(_notes(f"r{r}", 30), cut=(f"r{r}-cut", "Note", {})),
                    "next pages",
                )
            )
        run.llm.queue_response(text="done")

        await run.run("note")

        reasons = run.state_reasons()
        assert len(note.invocations) == 6
        assert "soft_stop_tools_withdrawn" in reasons
        assert "soft_stop_tools_withdrawn" in reasons
        # Nothing was resumed after the wind-down began.
        wound = reasons.index("soft_stop_notified")
        assert "tool_call_truncation_recovery" not in reasons[wound:]
        assert "output_length_exhausted" not in reasons
        assert not any("reactive" in reason for reason in reasons)
        assert run.engine._max_output_recovery_count == 0
        # The model never answers, so the wind-down runs out its rounds: the
        # run ends on that, the same way it does without any prose.
        assert "soft_stop_exhausted" in reasons


async def test_a_cut_terminal_call_is_resumed_during_the_wind_down(
    scenario: ScenarioFactory,
) -> None:
    """The wind-down closes what cannot run, never the call that is its way out."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = ScriptedTool(tool_name="Finalize", description="finish")
    run = scenario(
        tools=[note, finish],
        rc=default_rc(leader_tool_call_soft_cap=1, max_tool_calls_per_turn=24),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    run.llm.queue_response(text="the answer")
    # The wind-down is in force; the terminal call itself is the one cut.
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("w", 3), cut=("f-cut", "Finalize", {})), "writing")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    reasons = run.state_reasons()
    assert "tool_call_fan_out_closed" not in reasons[reasons.index("soft_stop_tools_withdrawn"):]
    assert "tool_call_truncation_recovery" in reasons


@pytest.mark.parametrize("stop_reason", ["length", "end_turn"])
@pytest.mark.parametrize("prose", [True, False])
async def test_a_lone_cut_call_closes_through_the_wind_down(
    scenario: ScenarioFactory, stop_reason: str, prose: bool
) -> None:
    """A message of one cut call and no sibling is not resumed once its tool is withdrawn."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            leader_tool_call_soft_cap=1,
            max_tool_calls_per_turn=24,
            model_context_window=16384,
        ),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    for r in range(5):
        stream = _fan_out([], cut=(f"c{r}", "Note", {}), stop_reason=stop_reason)
        run.llm.queue_scripted_stream(_with_prose(stream, "next pages") if prose else stream)
    run.llm.queue_response(text="done")

    await run.run("note")

    reasons = run.state_reasons()
    assert "soft_stop_tools_withdrawn" in reasons
    wound = reasons.index("soft_stop_tools_withdrawn")
    assert "tool_call_truncation_recovery" not in reasons[wound:]
    assert "output_length_exhausted" not in reasons
    assert run.engine._max_output_recovery_count == 0
    assert "soft_stop_exhausted" in reasons
    answers = [r.content for r in run.tool_results() if r.tool_call_id.startswith("c")]
    assert answers
    assert not any("Make fewer calls" in text for text in answers)
    assert not any("after 0 complete" in text for text in answers)
    if stop_reason == "length":
        assert all("no longer accepts calls to it" in text for text in answers)


async def test_an_overridden_text_for_a_lone_cut_call_is_used(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            leader_tool_call_soft_cap=1,
            max_tool_calls_per_turn=24,
            tool_call_cut_alone_text="{tool} is gone",
        ),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    run.llm.queue_scripted_stream(_fan_out([], cut=("c0", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    answers = {r.tool_call_id: r.content for r in run.tool_results()}
    assert answers["c0"] == "Note is gone"


# ---------------------------------------------------------------------------
# A re-driven resume keeps the message's count
# ---------------------------------------------------------------------------


async def test_a_run_re_driven_in_the_middle_of_a_length_cut_resume_keeps_the_count(
    scenario: ScenarioFactory,
) -> None:
    """A pod change between the cut and its resume must not hand out a fresh limit."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    rc = default_rc(
        max_tool_calls_per_turn=4, soft_stop_enabled=False, model_context_window=16384
    )
    run = scenario(tools=[note], rc=rc)
    taken: list[dict[str, Any]] = []
    original = run.engine._persist_snapshot

    async def spy() -> None:
        taken.append(run.engine.snapshot())
        await original()

    run.engine._persist_snapshot = spy  # type: ignore[method-assign]
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", 4), cut=("a-cut", "Note", {})), "working")
    )
    run.llm.queue_response(text="stop here")

    await run.run("note")

    # In process the resume settled: the count was not lent to what follows.
    assert run.engine._message_calls_carried is False
    held = [
        snapshot
        for snapshot in taken
        if snapshot["message_calls_admitted"] == 4 and snapshot["message_calls_carried"]
    ]
    assert held

    note_again = ScriptedTool(tool_name="Note", description="record a note")
    other = scenario(tools=[note_again], rc=rc)
    await other.engine.resume_from_snapshot(held[-1])
    assert other.engine._message_calls_admitted == 4
    assert other.engine._message_calls_carried is True
    other.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 3))
    other.llm.queue_response(text="done")

    await other.run(None)

    # Nothing was left of the message's limit but the call the cut left unrun,
    # the first of the re-ask.
    assert note_again.invocations == [{"v": "0"}]
    assert other.history_texts()[-1] == "done"
    assert other.engine._message_calls_carried is False


# ---------------------------------------------------------------------------
# A cut write keeps its recovery
# ---------------------------------------------------------------------------


async def test_a_cut_write_with_no_body_is_resumed_in_chunks_even_when_the_budget_refused_its_siblings(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    from protocore.contracts.types import ToolParameterSchema

    class _Write(ScriptedTool):
        @property
        def definition(self) -> Any:
            definition = super().definition
            return definition.model_copy(
                update={
                    "parameters": ToolParameterSchema(
                        properties={
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        required=["path", "content"],
                        chunkable_content_mutation=True,
                    )
                }
            )

    note = ScriptedTool(tool_name="Note", description="record a note")
    write = _Write(tool_name="Write", description="write a file")
    run = scenario(
        tools=[note, write],
        rc=default_rc(leader_tool_call_soft_cap=3, max_tool_calls_per_turn=24),
    )
    run.llm.queue_scripted_stream(
        _fan_out(_notes("n", 5), cut=("w-cut", "Write", {"path": "big.txt"}))
    )
    run.llm.queue_response(text="done")

    await run.run("write a big file")

    reasons = run.state_reasons()
    assert len(note.invocations) == 3
    if cut_on:
        # The fourth note is past the budget, so the stream stops there and
        # the model never gets to the write: there is nothing to resume.
        assert run.events_of(EventType.TOOL_CALL_STREAM_CUT)
        assert "tool_call_truncation_recovery" not in reasons
        assert [r.tool_call_id for r in run.tool_results()] == [f"n-{i}" for i in range(4)]
        return
    # The budget refused two siblings, and the write is still resumed rather
    # than answered as if the message had made too many calls.
    assert "tool_call_fan_out_closed" not in reasons
    assert "tool_call_truncation_recovery" in reasons
    assert not any("Make fewer calls" in r.content for r in run.tool_results())
    resumes = [
        message
        for message in run.engine.history_snapshot()
        if message.metadata.get(SYNTHETIC_RECOVERY_METADATA_KEY)
        == SYNTHETIC_RECOVERY_TRUNCATION_CONTINUE
    ]
    assert len(resumes) == 1


@pytest.mark.parametrize("prose", [True, False])
async def test_a_cut_write_with_a_body_is_salvaged_when_the_budget_refused_its_siblings(
    scenario: ScenarioFactory, prose: bool, cut_on: bool
) -> None:
    """The bytes the model already wrote are landed, not answered as too many calls."""
    from .test_long_file_convergence import (
        HEADER,
        TARGET,
        _converging_rc,
        _file_tools,
        _roles,
    )

    files: dict[str, str] = {}
    run = scenario(
        rc=_converging_rc(leader_tool_call_soft_cap=2, max_tool_calls_per_turn=24),
        tools=_file_tools(files),
        tool_roles=_roles(),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("r-0", "Read", {"path": TARGET})])
    stream = _fan_out(
        [("r-1", "Read", {"path": TARGET}), ("r-2", "Read", {"path": TARGET})],
        cut=("w-cut", "Write", {"path": TARGET, "content": HEADER}),
    )
    run.llm.queue_scripted_stream(_with_prose(stream, "writing it") if prose else stream)
    run.llm.queue_response(text="done")

    await run.run("write the file")

    reasons = run.state_reasons()
    assert len(HEADER) == 1_000
    if cut_on:
        # The second read is past the budget, so the stream stops there: the
        # model never writes the call the output cap would have cut, and no
        # byte of it exists to land.
        assert TARGET not in files
        assert run.events_of(EventType.TOOL_CALL_STREAM_CUT)
        assert _error_kinds(run)["r-2"] == "tool_call_cap"
        assert run.history_texts()[-1] == "done"
        return
    assert files[TARGET] == HEADER
    assert "longfile_truncation_salvaged_write" in reasons
    assert "tool_call_fan_out_closed" not in reasons
    # The budget still refused the sibling it had no room for.
    assert _error_kinds(run)["r-2"] == "tool_call_cap"
    assert not any("Make fewer calls" in r.content for r in run.tool_results())
    assert run.history_texts()[-1] == "done"


@pytest.mark.parametrize("prose", [True, False])
async def test_a_cut_write_with_a_body_is_salvaged_when_every_sibling_was_refused_per_message(
    scenario: ScenarioFactory, prose: bool
) -> None:
    """A resume stream whose siblings the message limit refuses still lands the write."""
    from .test_long_file_convergence import (
        HEADER,
        TARGET,
        _converging_rc,
        _file_tools,
        _roles,
    )

    files: dict[str, str] = {}
    run = scenario(
        rc=_converging_rc(max_tool_calls_per_turn=2),
        tools=_file_tools(files),
        tool_roles=_roles(),
    )
    first = _fan_out(
        [("r-0", "Read", {"path": TARGET}), ("r-1", "Read", {"path": TARGET})],
        cut=("x-cut", "Read", {}),
    )
    run.llm.queue_scripted_stream(_with_prose(first, "reading first"))
    second = _fan_out(
        [("r-2", "Read", {"path": TARGET})],
        cut=("w-cut", "Write", {"path": TARGET, "content": HEADER}),
    )
    run.llm.queue_scripted_stream(_with_prose(second, "now writing") if prose else second)
    run.llm.queue_response(text="done")

    await run.run("write the file")

    reasons = run.state_reasons()
    assert files[TARGET] == HEADER
    assert "longfile_truncation_salvaged_write" in reasons
    assert "tool_call_fan_out_closed" not in reasons
    assert _error_kinds(run)["r-2"] == "tool_call_cap"
    assert not any("Make fewer calls" in r.content for r in run.tool_results())
    assert run.history_texts()[-1] == "done"


# ---------------------------------------------------------------------------
# The recovery budget is settled by a closed message
# ---------------------------------------------------------------------------


async def test_a_closed_fan_out_settles_the_recovery_budget_before_the_next_message(
    scenario: ScenarioFactory, monkeypatch: Any
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    settled_at: list[int] = []
    budget_type = type(run.engine.recovery_budget)
    original = budget_type.settle

    def settle(self: Any) -> None:
        settled_at.append(len(run.requests))
        original(self)

    monkeypatch.setattr(budget_type, "settle", settle)
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 3), cut=("n-cut", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    # Once after the first request — the closed message — and once after the
    # second, which answered.
    assert settled_at == [1, 2]


# ---------------------------------------------------------------------------
# The budget of a subagent, a parked sibling, the prose gate
# ---------------------------------------------------------------------------


async def test_a_subagent_is_held_to_its_own_tool_call_budget(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            subagent_tool_call_soft_cap=4,
            leader_tool_call_soft_cap=0,
            max_tool_calls_per_turn=24,
        ),
        parent_run_id="run-parent",
        subagent_id="sub-1",
        root_run_id="run-root",
        run_depth=1,
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("b", 9))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(note.invocations) == 4
    assert run.engine._tool_call_ledger_seq == 4
    kinds = _error_kinds(run)
    answered = _kept([f"b-{i}" for i in range(9)], room=4, cut_on=cut_on)
    assert {kinds[i] for i in answered[4:]} == {"tool_call_cap"}
    assert "Not run: tool-call budget for this run is spent." in [
        r.content for r in run.tool_results()
    ]
    assert "soft_stop_notified" in run.state_reasons()


async def test_a_closed_fan_out_with_a_parked_sibling_waits_for_the_decision(
    scenario: ScenarioFactory, cut_on: bool
) -> None:
    from .conftest import require_approval

    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, approval_gate_web_enabled=True),
    )
    require_approval(run.hooks)
    run.llm.queue_scripted_stream(_fan_out(_notes("n", 5), cut=("n-cut", "Note", {})))

    await run.run("note")

    # The held call parks the run, and the run did not go on to a second
    # message on a call nobody has decided.
    assert run.engine.state.value == "awaiting"
    assert len(run.requests) == 1
    answered = [r.tool_call_id for r in run.tool_results()]
    assert "n-0" not in answered
    # The other admitted siblings ran and the ones past the limit were answered
    # as not run, all in the model's order.
    assert [i for i in answered if i.startswith("n-") and i != "n-cut"] == _kept(
        ["n-1", "n-2", "n-3", "n-4"], room=2, cut_on=cut_on
    )
    assert _error_kinds(run)["n-3"] == "tool_call_cap"


async def test_a_closed_fan_out_stopped_by_the_prose_gate_files_nothing_behind_the_question(
    scenario: ScenarioFactory,
) -> None:
    from protocore.contracts.tool_roles import ToolArgumentSlot, ToolRoleMap
    from protocore.contracts.types import TERMINAL_TOOL_METADATA_KEY

    finalize = ScriptedTool(
        tool_name="Finalize",
        content="filed",
        metadata={TERMINAL_TOOL_METADATA_KEY: True},
    )
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        rc=default_rc(finalize_prose_gate_enabled=True, max_tool_calls_per_turn=3),
        tools=[finalize, note],
        expected_terminal_tool="Finalize",
        tool_roles=ToolRoleMap.declare(
            {}, argument_aliases={ToolArgumentSlot.answer: ["answer"]}
        ),
    )
    run.llm.queue_scripted_stream(
        _fan_out(
            [("f-0", "Finalize", {"v": "done"}), ("n-0", "Note", {"v": "0"}), ("n-1", "Note", {"v": "1"})],
            cut=("n-cut", "Note", {}),
        )
    )
    run.llm.queue_response(text="y" * 400)

    await run.run("finish")

    assert finalize.invocations == []
    assert note.invocations == []
    vetoed = [r for r in run.tool_results() if r.tool_call_id == "f-0"]
    assert vetoed and vetoed[0].is_error
    assert "tool_call_fan_out_closed" in run.state_reasons()
    # Nothing is filed behind the question the gate asked: the cut call is not
    # answered by the close, and the wire repair pairs the rest.
    assert [r.tool_call_id for r in run.tool_results() if r.tool_call_id == "n-cut"] == []
    assert run.history_texts()[-1] == "y" * 400


# ---------------------------------------------------------------------------
# No mark outlives its message
# ---------------------------------------------------------------------------


def _terminal_tool(name: str = "Finalize") -> ScriptedTool:
    from protocore.contracts.types import TERMINAL_TOOL_METADATA_KEY

    return ScriptedTool(tool_name=name, content="filed", metadata={TERMINAL_TOOL_METADATA_KEY: True})


@pytest.mark.parametrize(
    ("limit", "rounds", "resumes"),
    [(24, 3, 3), (2, 1, 1)],
    ids=["defaults", "small"],
)
async def test_the_wind_down_after_an_exhausted_resume_runs_its_terminal_call_first_time(
    scenario: ScenarioFactory, limit: int, rounds: int, resumes: int
) -> None:
    """A resume cut until the recovery rounds run out hands its count to nobody."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = _terminal_tool()
    run = scenario(
        tools=[note, finish],
        rc=default_rc(max_tool_calls_per_turn=limit, max_output_recovery_rounds=rounds),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", limit), cut=("a-cut", "Note", {})), "working")
    )
    for index in range(resumes):
        run.llm.queue_scripted_stream(
            _with_prose(_fan_out([], cut=(f"b{index}", "Note", {})), "still working")
        )
    # Notes ahead of the terminal call are a tool the wind-down withdrew. They are
    # answered as withdrawn, not as calls past the limit of a message they are not
    # part of. If the count were lent, the first would be let through as the call
    # the count owes and the second refused: the terminal exemption alone would
    # not tell the two apart.
    run.llm.queue_multi_tool_call_response(
        tool_calls=[
            ("n-x", "Note", {"v": "x"}),
            ("n-y", "Note", {"v": "y"}),
            ("f-0", "Finalize", {"v": "x"}),
        ]
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("f-1", "Finalize", {"v": "y"})])
    run.llm.queue_response(text="done")

    await run.run("note")

    reasons = run.state_reasons()
    assert "soft_stop_tools_withdrawn" in reasons
    answers = {r.tool_call_id: r for r in run.tool_results()}
    for withdrawn in ("n-x", "n-y"):
        assert answers[withdrawn].is_error is True
        assert "per-message tool call limit" not in answers[withdrawn].content
        assert "terminal-only mode" in answers[withdrawn].content
    assert answers["f-0"].is_error is False
    assert "per-message tool call limit" not in answers["f-0"].content
    assert len(finish.invocations) == 1
    assert run.engine._message_calls_carried is False


async def test_a_recovery_that_runs_out_ends_the_run_without_a_mark_left_behind(
    scenario: ScenarioFactory,
) -> None:
    """With the wind-down off the run ends with an error; its count is not lent."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            max_tool_calls_per_turn=2, max_output_recovery_rounds=1, soft_stop_enabled=False
        ),
    )
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", 2), cut=("a-cut", "Note", {})), "working")
    )
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out([], cut=("b-cut", "Note", {})), "still working")
    )

    await run.run("note")

    assert "output_length_exhausted" in [
        evt.payload.get("kind") for evt in run.events_of(EventType.ERROR)
    ]
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


async def test_a_length_cut_message_that_parks_a_sibling_leaves_no_mark(
    scenario: ScenarioFactory,
) -> None:
    from .conftest import require_approval

    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, approval_gate_web_enabled=True),
    )
    require_approval(run.hooks)
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", 3), cut=("a-cut", "Note", {})), "working")
    )

    await run.run("note")

    assert run.engine.state.value == "awaiting"
    # The message waits for a decision and is not resumed, so what it spent is
    # not lent to the message that follows the decision, in memory or on disk.
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


async def test_a_length_cut_message_whose_sibling_is_terminal_leaves_no_mark(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = _terminal_tool()
    run = scenario(
        tools=[note, finish],
        rc=default_rc(max_tool_calls_per_turn=3),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_scripted_stream(
        _with_prose(
            _fan_out(
                [("f-0", "Finalize", {"v": "x"}), *_notes("n", 1)],
                cut=("n-cut", "Note", {}),
            ),
            "working",
        )
    )

    await run.run("finish")

    assert len(finish.invocations) == 1
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


class _StopOnCall(ScriptedTool):
    """A tool that cancels the run it belongs to as it is called."""

    on_call: Any = None

    async def invoke(self, context: Any, arguments: dict[str, Any]) -> Any:
        result = await super().invoke(context, arguments)
        if self.on_call is not None:
            self.on_call()
        return result


@pytest.mark.parametrize("stop_reason", ["length", "end_turn"])
async def test_a_cancel_between_the_siblings_of_a_cut_message_leaves_no_mark(
    scenario: ScenarioFactory, stop_reason: str
) -> None:
    note = _StopOnCall(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=4))
    note.on_call = run.engine.stop
    stream = _fan_out(_notes("n", 3), cut=("n-cut", "Note", {}), stop_reason=stop_reason)
    run.llm.queue_scripted_stream(
        _with_prose(stream, "working") if stop_reason == "length" else stream
    )

    await run.run("note")

    assert len(note.invocations) == 1
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


@pytest.mark.parametrize("stop_reason", ["length", "end_turn"])
async def test_a_message_closed_by_the_terminal_call_leaves_no_mark(
    scenario: ScenarioFactory, stop_reason: str
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = _terminal_tool()
    run = scenario(
        tools=[note, finish],
        rc=default_rc(max_tool_calls_per_turn=4),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_scripted_stream(
        _fan_out(
            [("n-0", "Note", {"v": "0"}), ("f-0", "Finalize", {"v": "x"})],
            cut=("n-cut", "Note", {}),
            stop_reason=stop_reason,
        )
    )

    await run.run("finish")

    assert len(finish.invocations) == 1
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


async def test_a_call_cut_under_an_ordinary_finish_that_parks_keeps_its_mark_for_the_re_ask(
    scenario: ScenarioFactory,
) -> None:
    """The one exit that keeps the mark: the re-ask follows the decision."""
    from .conftest import require_approval

    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(max_tool_calls_per_turn=3, approval_gate_web_enabled=True),
    )
    require_approval(run.hooks)
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )

    await run.run("note")

    assert run.engine.state.value == "awaiting"
    assert run.engine._message_calls_carried is True


# ---------------------------------------------------------------------------
# The terminal tool is not held to the per-message limit in the wind-down
# ---------------------------------------------------------------------------


async def test_the_terminal_call_is_admitted_past_the_per_message_limit_in_the_wind_down(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = _terminal_tool()
    run = scenario(
        tools=[note, finish],
        rc=default_rc(leader_tool_call_soft_cap=1, max_tool_calls_per_turn=2),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    run.llm.queue_multi_tool_call_response(
        tool_calls=[*_notes("w", 2), ("f-0", "Finalize", {"v": "x"})]
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    # The limit is two and two calls came ahead of it; the terminal call is
    # still the run's way out, and no call was turned away for the limit.
    assert len(finish.invocations) == 1
    assert "tool_call_cap" not in _error_kinds(run).values()
    assert "soft_stop_tools_withdrawn" in run.state_reasons()


# ---------------------------------------------------------------------------
# The wind-down is asked before a cut write is spared
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rounds", [1, 5])
async def test_a_cut_write_with_a_body_closes_through_the_wind_down(
    scenario: ScenarioFactory, rounds: int
) -> None:
    """A write the wind-down withdrew lands nothing, so it burns no recovery round."""
    from .test_long_file_convergence import HEADER, TARGET, _converging_rc, _file_tools, _roles

    files: dict[str, str] = {}
    run = scenario(
        rc=_converging_rc(leader_tool_call_soft_cap=1, max_tool_calls_per_turn=24),
        tools=_file_tools(files),
        tool_roles=_roles(),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("r-0", "Read", {"path": TARGET})])
    for index in range(rounds):
        run.llm.queue_scripted_stream(
            _with_prose(
                _fan_out([], cut=(f"w{index}", "Write", {"path": TARGET, "content": HEADER})),
                "writing",
            )
        )
    run.llm.queue_response(text="done")

    await run.run("write the file")

    reasons = run.state_reasons()
    wound = reasons.index("soft_stop_tools_withdrawn")
    assert "tool_call_truncation_recovery" not in reasons[wound:]
    assert "tool_call_fan_out_closed" in reasons[wound:]
    assert "output_length_exhausted" not in reasons
    assert run.engine._max_output_recovery_count == 0
    assert files == {}
    assert "soft_stop_exhausted" in reasons or run.history_texts()[-1] == "done"
    assert not any("Make fewer calls" in r.content for r in run.tool_results())


# ---------------------------------------------------------------------------
# A repeated fan-out cannot spend the limit again
# ---------------------------------------------------------------------------


async def test_a_repeated_fan_out_cut_under_an_ordinary_finish_stays_within_the_limit(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    for index in range(4):
        run.llm.queue_scripted_stream(
            _fan_out(_notes(f"r{index}", 3), cut=(f"r{index}-cut", "Note", {}), stop_reason="end_turn")
        )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert len(note.invocations) == 3
    assert run.history_texts()[-1] == "done"


async def test_a_one_call_re_ask_runs_at_limit_one(scenario: ScenarioFactory) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=1))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 2), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("b-0", "Note", {"v": "cut"})])
    run.llm.queue_response(text="done")

    await run.run("note")

    assert note.invocations == [{"v": "0"}, {"v": "cut"}]
    assert _error_kinds(run).get("b-0") is None
    assert run.history_texts()[-1] == "done"


async def test_a_lone_call_after_a_message_that_used_its_limit_is_not_a_second_limit(
    scenario: ScenarioFactory,
) -> None:
    """The call the cut left unrun is owed once: the message after it is fresh."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 2), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("b-0", "Note", {"v": "b0"})])
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("c", 3))
    run.llm.queue_response(text="done")

    await run.run("note")

    # Two, the re-ask's one, then a message of its own with a limit of two.
    assert len(note.invocations) == 5
    assert _error_kinds(run)["c-2"] == "tool_call_cap"


# ---------------------------------------------------------------------------
# What a cut call is told when the wind-down closed its message
# ---------------------------------------------------------------------------


async def test_a_cut_call_with_siblings_closed_by_the_wind_down_is_not_told_to_make_fewer_calls(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(
        tools=[note],
        rc=default_rc(
            leader_tool_call_soft_cap=1, max_tool_calls_per_turn=24, model_context_window=16384
        ),
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("s", 2), cut=("c1", "Note", {})), "more")
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    answers = {r.tool_call_id: r.content for r in run.tool_results()}
    assert "no longer accepts calls to it" in answers["c1"]
    assert "Make fewer calls" not in answers["c1"]
    assert "after 2 complete" not in answers["c1"]


async def test_a_cut_call_closed_by_the_per_message_limit_is_still_told_to_make_fewer_calls(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2, soft_stop_enabled=False))
    run.llm.queue_scripted_stream(_fan_out(_notes("s", 2), cut=("c1", "Note", {})))
    run.llm.queue_response(text="done")

    await run.run("note")

    answers = {r.tool_call_id: r.content for r in run.tool_results()}
    assert "Make fewer calls" in answers["c1"]
    assert "after 2 complete" in answers["c1"]


def _landing_replaced_by(monkeypatch: pytest.MonkeyPatch, landing: Any) -> None:
    """Swap the step that lands a salvaged partial, in the installed policy."""
    import dataclasses

    from protocore.runtime.turn_policies.output_cap import OutputCapRecoveryPolicy

    policy = next(
        p for p in _query._CORE_TURN_POLICIES.policies if isinstance(p, OutputCapRecoveryPolicy)
    )
    monkeypatch.setattr(
        policy, "_salvage", dataclasses.replace(policy._salvage, land_partial=landing)
    )


async def test_a_salvaged_partial_that_parks_leaves_no_mark(
    scenario: ScenarioFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from protocore.runtime.events import TurnEvent

    from .test_long_file_convergence import HEADER, TARGET, _converging_rc, _file_tools, _roles

    async def landing(engine: Any, call: Any, partial: str) -> Any:
        yield TurnEvent(
            type=EventType.TOOL_CALL_PENDING,
            run_id=engine.config.run_id,
            payload={"tool_call_id": call.id, "requires_approval": True},
        )

    _landing_replaced_by(monkeypatch, landing)
    run = scenario(
        rc=_converging_rc(max_tool_calls_per_turn=24), tools=_file_tools({}), tool_roles=_roles()
    )
    run.llm.queue_scripted_stream(
        _with_prose(
            _fan_out(
                [("r-0", "Read", {"path": TARGET})],
                cut=("w-cut", "Write", {"path": TARGET, "content": HEADER}),
            ),
            "writing",
        )
    )

    await run.run("write the file")

    assert run.engine.state.value == "awaiting"
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


async def test_a_cancel_while_partials_are_landed_leaves_no_mark(
    scenario: ScenarioFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from .test_long_file_convergence import HEADER, TARGET, _converging_rc, _file_tools, _roles

    landed: list[str] = []

    async def landing(engine: Any, call: Any, partial: str) -> Any:
        landed.append(call.id)
        engine.stop()
        return
        yield  # pragma: no cover - makes this a generator

    _landing_replaced_by(monkeypatch, landing)
    run = scenario(
        rc=_converging_rc(max_tool_calls_per_turn=24), tools=_file_tools({}), tool_roles=_roles()
    )
    body = {"path": TARGET, "content": HEADER}
    # Two cut writes in one message: the cancel lands while the first is landed.
    first = _fan_out([], cut=("w-0", "Write", body))
    second = _fan_out([], cut=("w-1", "Write", body))
    run.llm.queue_scripted_stream(_with_prose([*first[:-1], *second[1:]], "writing"))

    await run.run("write the file")

    assert landed == ["w-0"]
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


# ---------------------------------------------------------------------------
# A held resume that fails at the provider hands its count to nobody
# ---------------------------------------------------------------------------


class _ProviderDropsOnCall(InMemoryLLMProvider):
    """The scripted provider, whose stream number ``drops_on`` dies mid-reply."""

    def __init__(self, drops_on: int) -> None:
        super().__init__()
        self._drops_on = drops_on

    async def stream_with_tools(self, request: Any) -> Any:
        if len(self.calls) == self._drops_on:
            self._calls.append(request)
            yield LLMStreamEvent(name="message_start", payload={})
            raise classified(LLMStreamIdleError("went quiet"), "timeout")
        async for event in super().stream_with_tools(request):
            yield event


async def test_a_held_resume_that_fails_at_the_provider_leaves_the_wind_down_a_count_of_its_own(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    finish = _terminal_tool()
    llm = _ProviderDropsOnCall(drops_on=1)
    run = scenario(
        tools=[note, finish],
        rc=default_rc(max_tool_calls_per_turn=2, llm_transient_error_retry_max_attempts=0),
        expected_terminal_tool="Finalize",
        llm_provider=llm,
    )
    # A cut with prose and a full message; the resume dies at the provider.
    llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", 2), cut=("a-cut", "Note", {})), "working")
    )
    llm.queue_multi_tool_call_response(
        tool_calls=[
            ("n-x", "Note", {"v": "x"}),
            ("n-y", "Note", {"v": "y"}),
            ("f-0", "Finalize", {"v": "x"}),
        ]
    )
    llm.queue_response(text="done")

    await run.run("note")

    reasons = run.state_reasons()
    assert "soft_stop_tools_withdrawn" in reasons
    answers = {r.tool_call_id: r for r in run.tool_results()}
    # The sibling is told the tool is gone, not that the message made too many
    # calls; the terminal call runs.
    for withdrawn in ("n-x", "n-y"):
        assert answers[withdrawn].is_error is True
        assert "per-message tool call limit" not in answers[withdrawn].content
        assert "terminal-only mode" in answers[withdrawn].content
    assert answers["f-0"].is_error is False
    assert len(finish.invocations) == 1
    assert run.engine._message_calls_carried is False
    assert run.engine.snapshot()["message_calls_carried"] is False


# ---------------------------------------------------------------------------
# The wind-down admits one call of the terminal surface past the limit
# ---------------------------------------------------------------------------


async def test_a_terminal_surface_tool_that_does_not_end_the_batch_runs_once_past_the_limit(
    scenario: ScenarioFactory,
) -> None:
    """A surface tool that answers "not yet" cannot be fanned out without bound."""
    limit = 4
    note = ScriptedTool(tool_name="Note", description="record a note")
    # Not marked terminal, so a successful call does not end the batch.
    finish = ScriptedTool(tool_name="Finalize", content="not yet")
    run = scenario(
        tools=[note, finish],
        rc=default_rc(leader_tool_call_soft_cap=1, max_tool_calls_per_turn=limit),
        expected_terminal_tool="Finalize",
    )
    run.llm.queue_multi_tool_call_response(tool_calls=[("n-0", "Note", {"v": "0"})])
    messages = 3
    for index in range(messages):
        run.llm.queue_multi_tool_call_response(
            tool_calls=[(f"f{index}-{i}", "Finalize", {"v": str(i)}) for i in range(40)]
        )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert "soft_stop_tools_withdrawn" in run.state_reasons()
    refused = {call_id for call_id, kind in _error_kinds(run).items() if kind == "tool_call_cap"}
    for index in range(messages):
        # The limit's worth of calls, and the one the run's way out is owed.
        refused_here = [call_id for call_id in refused if call_id.startswith(f"f{index}-")]
        assert len(refused_here) == 40 - (limit + 1), (index, len(refused_here))
    # The one owed is the first of the message; the last is turned away.
    assert "f0-0" not in refused
    assert "f0-39" in refused
    assert len(finish.invocations) == messages * (limit + 1)


async def test_a_re_ask_of_the_cut_call_with_the_next_step_runs_the_cut_call(
    scenario: ScenarioFactory,
) -> None:
    """The cut call comes first in the re-ask and is owed once, with company or not."""
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=3))
    run.llm.queue_scripted_stream(
        _fan_out(_notes("a", 3), cut=("a-cut", "Note", {}), stop_reason="end_turn")
    )
    run.llm.queue_multi_tool_call_response(
        tool_calls=[("b-0", "Note", {"v": "cut"}), ("b-1", "Note", {"v": "next"})]
    )
    run.llm.queue_response(text="done")

    await run.run("note")

    assert note.invocations[:4] == [{"v": "0"}, {"v": "1"}, {"v": "2"}, {"v": "cut"}]
    kinds = _error_kinds(run)
    assert kinds.get("b-0") is None
    assert kinds["b-1"] == "tool_call_cap"
    assert len(note.invocations) == 4
    assert run.history_texts()[-1] == "done"


async def test_the_message_after_a_closed_fan_out_does_not_inherit_the_count_of_its_resume(
    scenario: ScenarioFactory,
) -> None:
    note = ScriptedTool(tool_name="Note", description="record a note")
    run = scenario(tools=[note], rc=default_rc(max_tool_calls_per_turn=2, soft_stop_enabled=False))
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("a", 2), cut=("a-cut", "Note", {})), "working")
    )
    # The resume spends the limit again: its call is refused and the message closes.
    run.llm.queue_scripted_stream(
        _with_prose(_fan_out(_notes("b", 1), cut=("b-cut", "Note", {})), "more")
    )
    run.llm.queue_multi_tool_call_response(tool_calls=_notes("c", 2))
    run.llm.queue_response(text="done")

    await run.run("note")

    assert "tool_call_fan_out_closed" in run.state_reasons()
    kinds = _error_kinds(run)
    assert kinds["b-0"] == "tool_call_cap"
    # The next message is a fresh one: its two calls both run.
    assert "c-0" not in kinds
    assert "c-1" not in kinds
    assert len(note.invocations) == 4
    assert run.engine._message_calls_carried is False
