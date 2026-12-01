"""A routine compaction pass takes the turns the seed carried in before the run's own work.

A session seed can fill most of the window with earlier turns. Masking is
oldest first, so it reaches those first; but the summarising tiers and the
floor used to leave every seeded message alone outside reactive recovery, so
once masking had nothing left the run's own tool results were summarised or
removed while the earlier turns stayed whole. These tests pin the order that
replaces it, and each rule that keeps it safe:

* seeded spans go first, and the run's own results stay as they were while any
  are left;
* the order is not the depth: a pass stops once the prompt is where it aims,
  counting the seeded turns as fixed, whichever of the estimate and the
  provider's count opened it, and leaves the newest seeded turns' answers, up
  to a share of the window;
* a span is never part seeded and part the run's, and a replacement for a
  seeded span carries the seed tag;
* the newest ``compaction_seed_min_keep_turns`` seeded turns stay whole;
* with ``compaction_seeded_turns_first_enabled`` off the order is the old one;
* recovery after a provider rejection is not changed by either setting.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

from protocore.contracts.llm import LLMRequest, LLMResponse
from protocore.contracts.runtime_constants import LoopConstants
from protocore.contracts.types import (
    COMPACTION_SUMMARY_METADATA_KEY,
    SESSION_HISTORY_SEED_METADATA_KEY,
    SESSION_SEED_ANSWER_METADATA_KEY,
    Message,
    MessageRole,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from protocore.runtime.context.budgets import derive_budgets
from protocore.runtime.context.compaction import (
    CompactionState,
    _expected_summary_tokens,
    _floor_units,
    _seed_protected_indices,
    _seeded_answer_indices,
    estimate_history_tokens,
    estimate_message_tokens,
    floor_has_work,
    is_ledger,
    removable_indices,
    run_floor,
    tier3_has_work,
)
from protocore.runtime.context.ledger import LEDGER_METADATA_KEY
from protocore.runtime.context.manager import ContextManager
from protocore.tests_support.adapters import InMemoryBlobStore, InMemoryLLMProvider

_SEED: dict[str, Any] = {SESSION_HISTORY_SEED_METADATA_KEY: True}
_WINDOW = 65_536
_SEED_MARK = "SEEDMARK"
_OWN_MARK = "OWNMARK"


class _Summariser(InMemoryLLMProvider):
    """A summariser that answers every call and remembers what it was shown."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    async def complete_text(self, request: LLMRequest) -> LLMResponse:
        self.prompts.append(json.dumps([m.model_dump(mode="json") for m in request.messages]))
        self.queue_response(text="## Progress\ncondensed")
        return await super().complete_text(request)


def _rc(**overrides: Any) -> LoopConstants:
    return LoopConstants(model_context_window=_WINDOW, compaction_keep_recent_turns=2, **overrides)


def _text(mark: str, tokens: int, rc: LoopConstants) -> str:
    """A text of about ``tokens`` estimated tokens that carries ``mark`` on every line."""
    unit = f"{mark} detail line with several more words. "
    per_unit = estimate_message_tokens(Message(role=MessageRole.user, content_blocks=[TextBlock(text=unit)]), rc)
    return unit * max(1, tokens // per_unit)


def _blob(message: Message) -> str:
    """Everything a message carries, tool arguments and results included."""
    return message.model_dump_json()


def _round(call: str, mark: str, tokens: int, rc: LoopConstants, *, seeded: bool) -> list[Message]:
    meta = dict(_SEED) if seeded else {}
    return [
        Message(
            role=MessageRole.assistant,
            content_blocks=[ToolUseBlock(tool_call_id=call, name="lookup", arguments_json=json.dumps({"q": mark}))],
            metadata=dict(meta),
        ),
        Message(
            role=MessageRole.tool,
            content_blocks=[ToolResultBlock(tool_call_id=call, content=_text(mark, tokens, rc))],
            metadata=dict(meta),
        ),
    ]


def _user(text: str, *, seeded: bool) -> Message:
    return Message(role=MessageRole.user, content_blocks=[TextBlock(text=text)], metadata=dict(_SEED) if seeded else {})


def _assistant(text: str, *, seeded: bool) -> Message:
    return Message(
        role=MessageRole.assistant, content_blocks=[TextBlock(text=text)], metadata=dict(_SEED) if seeded else {}
    )


def _seeded_turns(rc: LoopConstants, *, turns: int = 2, tokens: int = 6_000) -> list[Message]:
    """``turns`` earlier turns, oldest first, each a question, a tool exchange and an answer."""
    history: list[Message] = []
    for n in range(turns):
        mark = f"{_SEED_MARK}-{n}"
        history.append(_user(f"{mark} question", seeded=True))
        history.extend(_round(f"seed-call-{n}", mark, tokens, rc, seeded=True))
        history.append(_assistant(f"{mark} answer", seeded=True))
    return history


def _own_run(rc: LoopConstants, *, rounds: int = 3, tokens: int = 2_500) -> list[Message]:
    history = [_user("THE TASK of this run", seeded=False)]
    for n in range(rounds):
        history.extend(_round(f"own-call-{n}", f"{_OWN_MARK}-{n}", tokens, rc, seeded=False))
    return history


def _overhead_for(history: list[Message], rc: LoopConstants, *, over: int = 2_000) -> int:
    """An overhead that puts the prompt ``over`` tokens above the trigger."""
    trigger = derive_budgets(rc).compaction_trigger_tokens
    return max(0, trigger + over - estimate_history_tokens(history, rc))


def _manager(rc: LoopConstants, llm: InMemoryLLMProvider | None) -> ContextManager:
    return ContextManager(rc=rc, blob_store=InMemoryBlobStore(), compaction_llm=llm)


async def _routine(manager: ContextManager, history: list[Message], rc: LoopConstants, **kwargs: Any) -> Any:
    return await manager.run_compaction(
        history=history,
        compaction_state=kwargs.pop("state", CompactionState()),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(history, rc, over=kwargs.pop("over", 2_000)),
        **kwargs,
    )


def _alive(history: list[Message], needle: str) -> bool:
    """Whether ``needle`` is still carried by a message that is neither a replacement nor the ledger."""
    return any(needle in _blob(m) for m in history if not _is_replacement(m) and not is_ledger(m))


def _own_results(history: list[Message]) -> list[str]:
    return [
        block.content
        for message in history
        if message.role is MessageRole.tool and not message.metadata.get(SESSION_HISTORY_SEED_METADATA_KEY)
        for block in message.content_blocks
        if isinstance(block, ToolResultBlock)
    ]


def _seeded(message: Message) -> bool:
    return message.metadata.get(SESSION_HISTORY_SEED_METADATA_KEY) is True


def _is_replacement(message: Message) -> bool:
    return message.metadata.get(COMPACTION_SUMMARY_METADATA_KEY) is True


def _check_provenance(history: list[Message]) -> None:
    """Every replacement standing before this run's task is seeded; every one after it is not."""
    task = next(
        idx for idx, m in enumerate(history) if m.role is MessageRole.user and "THE TASK" in m.text
    )
    for idx, message in enumerate(history):
        if _is_replacement(message) and not is_ledger(message):
            assert _seeded(message) is (idx < task), (idx, message.text[:80])


# --- settings -------------------------------------------------------------


def test_the_settings_default_to_seeds_first_and_one_kept_turn() -> None:
    rc = LoopConstants()
    assert rc.compaction_seeded_turns_first_enabled is True
    assert rc.compaction_seed_min_keep_turns == 1
    with pytest.raises(ValidationError):
        LoopConstants(compaction_seed_min_keep_turns=-1)


# --- the order -------------------------------------------------------------


@pytest.mark.asyncio
async def test_seeded_turns_are_summarised_before_any_of_the_runs_own_results() -> None:
    rc = _rc()
    seeded = _seeded_turns(rc)
    own = _own_run(rc)
    history = seeded + own
    own_before = _own_results(history)
    llm = _Summariser()

    attempt = await _routine(_manager(rc, llm), history, rc)

    assert attempt.tier2 is not None and attempt.tier2.turns_summarised > 0
    # The run's own results are as they were, unmasked and unsummarised.
    assert _own_results(history) == own_before
    assert sum(1 for m in history if m.role is MessageRole.assistant and m.content_blocks and isinstance(m.content_blocks[0], ToolUseBlock)) >= 3
    # The older seeded turn went; the newest one is whole.
    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    assert any(f"{_SEED_MARK}-1 question" in _blob(m) for m in history)
    assert any(f"{_SEED_MARK}-1 answer" in _blob(m) for m in history)
    assert [m.text for m in history if m.role is MessageRole.user and "THE TASK" in m.text] == ["THE TASK of this run"]
    _check_provenance(history)


@pytest.mark.asyncio
async def test_no_summary_is_asked_for_over_seeded_and_own_messages_together() -> None:
    rc = _rc(compaction_seed_min_keep_turns=0)
    history = _seeded_turns(rc) + _own_run(rc, rounds=5)
    llm = _Summariser()

    await _routine(_manager(rc, llm), history, rc, over=10_000)

    kinds = ["seed" if _SEED_MARK in prompt else "own" for prompt in llm.prompts]
    assert {"seed", "own"} <= set(kinds)
    for prompt in llm.prompts:
        assert not (_SEED_MARK in prompt and _OWN_MARK in prompt)
    # The seeded spans are all asked for before the first of the run's own.
    assert kinds == sorted(kinds, key=lambda kind: kind != "seed")
    _check_provenance(history)


@pytest.mark.asyncio
async def test_a_replacement_for_seeded_spans_keeps_the_seed_tag() -> None:
    rc = _rc()
    history = _seeded_turns(rc) + _own_run(rc)

    await _routine(_manager(rc, _Summariser()), history, rc)

    replacements = [m for m in history if _is_replacement(m)]
    assert replacements
    assert all(_seeded(m) for m in replacements)
    # Nothing of this run's was turned into a seeded message, or the reverse.
    assert not any(_seeded(m) for m in history[-6:])
    assert all(not _seeded(m) for m in history if _OWN_MARK in _blob(m))


@pytest.mark.asyncio
async def test_the_floor_takes_seeded_spans_before_the_runs_own_results() -> None:
    rc = _rc()
    history = _seeded_turns(rc) + _own_run(rc)
    own_before = _own_results(history)

    attempt = await _routine(_manager(rc, None), history, rc, over=500)

    assert attempt.floor is not None and attempt.floor.messages_dropped > 0
    assert _own_results(history) == own_before
    digests = [m for m in history if "kind='floor'" in m.text]
    assert digests and all(_seeded(m) for m in digests)
    _check_provenance(history)


@pytest.mark.asyncio
async def test_the_runs_own_spans_are_reached_only_when_no_seeded_span_is_left() -> None:
    rc = _rc()
    history = _seeded_turns(rc) + _own_run(rc, rounds=5)
    kept_turn = [m.model_dump_json() for m in history[4:8]]
    # More than the seeded turn that may go can give.
    attempt = await _routine(_manager(rc, None), history, rc, over=14_000)

    assert attempt.floor is not None
    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    own = _own_results(history)
    assert len(own) < 5
    # The oldest of the run's own results went first; the newest are still there.
    assert any(f"{_OWN_MARK}-4" in text for text in own)
    assert not any(f"{_OWN_MARK}-0" in text for text in own)
    # The newest seeded turn survived all of it.
    assert [m.model_dump_json() for m in history if f"{_SEED_MARK}-1" in _blob(m)][:1] == kept_turn[:1]
    _check_provenance(history)


@pytest.mark.asyncio
async def test_an_operator_steer_the_floor_takes_is_quoted_by_the_ledger_first() -> None:
    rc = _rc()
    seeded = _seeded_turns(rc, turns=1)
    own = _own_run(rc, rounds=5)
    steer = _user("STEER: use the second catalogue only", seeded=False)
    history = seeded + own[:3] + [steer] + own[3:]

    await _routine(_manager(rc, None), history, rc, over=16_000)

    assert not any("STEER" in m.text for m in history if not is_ledger(m))
    ledger = "\n".join(m.text for m in history if is_ledger(m))
    assert "STEER: use the second catalogue only" in ledger


# --- the newest seeded turns ----------------------------------------------


@pytest.mark.asyncio
async def test_min_keep_turns_leaves_the_newest_seeded_turns_whole() -> None:
    rc = _rc(compaction_seed_min_keep_turns=2)
    history = _seeded_turns(rc, turns=3) + _own_run(rc)
    kept = [m.model_dump_json() for m in history[4:12]]

    await _routine(_manager(rc, _Summariser()), history, rc)

    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    survivors = [m.model_dump_json() for m in history if f"{_SEED_MARK}-1" in _blob(m) or f"{_SEED_MARK}-2" in _blob(m)]
    assert survivors == kept


@pytest.mark.asyncio
async def test_zero_min_keep_lets_the_pass_take_every_seeded_turn() -> None:
    rc = _rc(compaction_seed_min_keep_turns=0)
    history = _seeded_turns(rc) + _own_run(rc, rounds=5)

    await _routine(_manager(rc, _Summariser()), history, rc, over=10_000)

    # The newest seeded turn went too, which the default would have kept.
    assert not _alive(history, f"{_SEED_MARK}-1 detail") and not _alive(history, f"{_SEED_MARK}-0 detail")


@pytest.mark.asyncio
async def test_a_floor_keeps_the_newest_seeded_turn_even_when_the_run_has_to_give_way() -> None:
    rc = _rc()
    history = _seeded_turns(rc) + _own_run(rc, rounds=6)

    await _routine(_manager(rc, None), history, rc, over=24_000)

    assert any(f"{_SEED_MARK}-1 question" in _blob(m) for m in history)
    assert any(f"{_SEED_MARK}-1 answer" in _blob(m) for m in history)
    assert history[-1].role is MessageRole.tool and _OWN_MARK in _blob(history[-1])


# --- switched off ---------------------------------------------------------


@pytest.mark.asyncio
async def test_with_the_setting_off_seeded_turns_stay_and_the_runs_own_results_go() -> None:
    rc = _rc(compaction_seeded_turns_first_enabled=False)
    history = _seeded_turns(rc) + _own_run(rc, rounds=5)
    seeded_before = [m.model_dump_json() for m in history if _seeded(m)]

    attempt = await _routine(_manager(rc, _Summariser()), history, rc, over=4_000)

    assert attempt.tier2 is not None and attempt.tier2.turns_summarised > 0
    assert [m.model_dump_json() for m in history if _seeded(m)] == seeded_before
    assert len(_own_results(history)) < 5


def test_with_the_setting_off_the_seeded_turns_are_not_removable_and_no_probe_finds_work_in_them() -> None:
    rc = _rc(compaction_seeded_turns_first_enabled=False)
    history = _seeded_turns(rc)
    manager = _manager(rc, _Summariser())

    assert not removable_indices(history, rc)
    assert not manager.has_proactive_work(history, CompactionState(), force=False)
    assert not floor_has_work(history, rc)


def test_with_the_setting_on_the_probe_finds_the_seeded_turns() -> None:
    rc = _rc()
    history = _seeded_turns(rc)
    manager = _manager(rc, _Summariser())

    assert manager.has_proactive_work(history, CompactionState(), force=False)
    assert removable_indices(history, rc, seeds_first_keep_turns=rc.compaction_seed_min_keep_turns)


# --- recovery after a rejection is unchanged ------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_reactive_recovery_ignores_both_settings(enabled: bool) -> None:
    rc = _rc(compaction_seeded_turns_first_enabled=enabled, compaction_seed_min_keep_turns=5)
    history = _seeded_turns(rc) + _own_run(rc)

    attempt = await _manager(rc, _Summariser()).force_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(history, rc),
        reactive=True,
    )

    assert attempt.tokens_after < attempt.tokens_before
    # Every seeded turn, the newest included, is open to recovery whatever the settings say.
    assert not _alive(history, f"{_SEED_MARK}-1 detail") and not _alive(history, f"{_SEED_MARK}-0 detail")
    _check_provenance(history)


# --- the pieces ------------------------------------------------------------


def test_the_protected_seeded_positions_are_the_newest_turns_from_their_operator_message() -> None:
    rc = _rc()
    history = _seeded_turns(rc, turns=3) + _own_run(rc)
    turn_len = 4

    def protected(keep: int | None, *, reactive: bool = False) -> frozenset[int]:
        return _seed_protected_indices(history, compact_seeded_history=reactive, seeds_first_keep_turns=keep)

    everything = frozenset(range(3 * turn_len))
    assert protected(None) == everything
    assert protected(0) == frozenset()
    assert protected(1) == frozenset(range(2 * turn_len, 3 * turn_len))
    assert protected(2) == frozenset(range(turn_len, 3 * turn_len))
    assert protected(9) == everything
    assert protected(1, reactive=True) == frozenset()


def test_a_seeded_history_without_an_operator_message_protects_nothing_to_keep() -> None:
    rc = _rc()
    history = [m for m in _seeded_turns(rc, turns=1) if m.role is not MessageRole.user] + _own_run(rc)

    assert _seed_protected_indices(history, compact_seeded_history=False, seeds_first_keep_turns=1) == frozenset()


def test_floor_units_put_seeded_spans_first_and_never_mix_provenance() -> None:
    rc = _rc()
    history = _seeded_turns(rc) + _own_run(rc, rounds=5)

    units = _floor_units(
        history,
        rc,
        keep_recent_turns=None,
        protect_tail_from_index=None,
        compact_seeded_history=False,
        seeds_first_keep_turns=0,
    )

    assert units
    flags = [_seeded(history[unit[0]]) for unit in units]
    assert flags == sorted(flags, reverse=True)
    for unit in units:
        assert len({_seeded(history[i]) for i in unit}) == 1
    # Without it, no seeded position is reachable.
    plain = _floor_units(
        history, rc, keep_recent_turns=None, protect_tail_from_index=None, compact_seeded_history=False
    )
    assert not any(_seeded(history[i]) for unit in plain for i in unit)


@pytest.mark.asyncio
async def test_a_mixed_unit_is_left_alone_by_the_floor() -> None:
    rc = _rc()
    seeded_call = _round("mixed", f"{_SEED_MARK}-mixed", 3_000, rc, seeded=True)
    # A result of this run answering a call the seed carried.
    seeded_call[1] = seeded_call[1].model_copy(update={"metadata": {}})
    history = [_user("older seeded question", seeded=True), *seeded_call, *_own_run(rc)]
    before = [m.model_dump_json() for m in history]

    result = await run_floor(
        history,
        rc,
        free_target_tokens=50_000,
        seeds_first_keep_turns=0,
        ledger=None,
        blob_store=InMemoryBlobStore(),
    )

    mixed_survive = [m.model_dump_json() for m in history if "mixed" in m.model_dump_json()]
    assert mixed_survive == [m for m in before if "mixed" in m]
    # What could be removed was: the seeded question, whole, before anything else.
    assert result.messages_dropped > 0
    assert not _alive(history, "older seeded question")


def test_seeded_fold_spans_are_listed_before_the_runs_own() -> None:
    from protocore.runtime.context.compaction import _fold_spans, _wrap_compaction_summary

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1)

    def summary(idx: int, *, seeded: bool) -> Message:
        meta: dict[str, Any] = {COMPACTION_SUMMARY_METADATA_KEY: True}
        if seeded:
            meta.update(_SEED)
        return Message(
            role=MessageRole.user,
            content_blocks=[TextBlock(text=_wrap_compaction_summary(f"k{idx}", f"step {idx} " * 40))],
            metadata=meta,
        )

    history = [
        summary(0, seeded=False),
        summary(1, seeded=False),
        _assistant("between", seeded=False),
        summary(2, seeded=True),
        summary(3, seeded=True),
        _assistant("between", seeded=True),
        _user("last", seeded=False),
    ]
    spans = _fold_spans(history, len(history), rc, seeds_first_keep_turns=0)
    assert [_seeded(history[start]) for start, _end in spans] == [True, False]
    # Routine, seeds protected: only the run's own span.
    assert [_seeded(history[start]) for start, _end in _fold_spans(history, len(history), rc)] == [False]
    assert tier3_has_work(history, rc, seeds_first_keep_turns=0)


# --- the operator's seeded words ---------------------------------------------

_RULE = "RULE: answer only with books published after 2015"
_SECOND = "SEEDMARK second question " + "with a long explanation of what is wanted. " * 40


def _ledger_text(history: list[Message]) -> str:
    return "\n".join(m.text for m in history if is_ledger(m))


def _rule_history(rc: LoopConstants) -> list[Message]:
    seeded = _seeded_turns(rc, turns=3)
    seeded[0] = _user(_RULE, seeded=True)
    return seeded + _own_run(rc, rounds=2)


@pytest.mark.asyncio
async def test_a_seeded_question_the_floor_takes_is_quoted_by_the_ledger_first() -> None:
    rc = _rc()
    history = _rule_history(rc)

    attempt = await _routine(_manager(rc, None), history, rc, over=9_000)

    assert attempt.floor is not None and attempt.floor.messages_dropped > 0
    assert not _alive(history, "RULE:")
    assert _RULE in _ledger_text(history)


@pytest.mark.asyncio
async def test_a_seeded_question_stays_whole_in_the_summarising_tier_and_is_kept_by_the_ledger_after_it() -> None:
    rc = _rc()
    history = _rule_history(rc)
    llm = _Summariser()

    # Summaries first: the question is not handed to the summariser, its tool
    # exchange and answer are.
    attempt = await _routine(_manager(rc, llm), history, rc, over=2_000)

    assert attempt.tier2 is not None and attempt.tier2.turns_summarised > 0
    assert _alive(history, _RULE)
    assert not any(_RULE in prompt for prompt in llm.prompts)
    assert not _alive(history, f"{_SEED_MARK}-0 detail")

    # Then the floor, when the summaries were not enough: the wording is in the ledger.
    state = CompactionState()
    await _routine(_manager(rc, None), history, rc, state=state, over=12_000)
    assert not _alive(history, "RULE:")
    assert _RULE in _ledger_text(history)


def _foldable_history(rc: LoopConstants) -> list[Message]:
    def summary(idx: int, *, seeded: bool) -> Message:
        from protocore.runtime.context.compaction import _wrap_compaction_summary

        meta: dict[str, Any] = {COMPACTION_SUMMARY_METADATA_KEY: True}
        if seeded:
            meta.update(_SEED)
        return Message(
            role=MessageRole.user,
            content_blocks=[TextBlock(text=_wrap_compaction_summary(f"k{idx}", f"step {idx} " * 40))],
            metadata=meta,
        )

    return [
        _user(_RULE, seeded=True),
        _user(_SECOND, seeded=True),
        _assistant("seeded answer", seeded=True),
        _user("THE TASK of this run", seeded=False),
        summary(0, seeded=False),
        summary(1, seeded=False),
        _assistant("between", seeded=False),
        _user("kept turn", seeded=False),
        _assistant("kept answer", seeded=False),
    ]


@pytest.mark.asyncio
async def test_a_seeded_question_the_fold_takes_is_quoted_by_the_ledger_first() -> None:
    from protocore.runtime.context.compaction import run_tier3_fold
    from protocore.runtime.context.ledger import Ledger

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1, compaction_seed_min_keep_turns=0)
    history = _foldable_history(rc)
    ledger = Ledger()

    result = await run_tier3_fold(
        history,
        _Summariser(),
        CompactionState(),
        rc,
        model_name="m",
        keep_recent_turns=1,
        seeds_first_keep_turns=0,
        ledger=ledger,
    )

    assert result.spans_folded >= 1
    assert not any(_RULE in m.text for m in history)
    assert [quote.text for quote in ledger.operator if "RULE" in quote.text] == [_RULE]
    assert _SECOND.strip() in [quote.text for quote in ledger.operator]


@pytest.mark.asyncio
async def test_the_fold_leaves_the_runs_own_spans_for_a_later_pass_while_a_seeded_span_is_left() -> None:
    from protocore.runtime.context.compaction import run_tier3_fold

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1)
    history = _foldable_history(rc)
    own_before = [m.model_dump_json() for m in history if _is_replacement(m) and not _seeded(m)]
    assert len(own_before) == 2

    first = await run_tier3_fold(
        history, _Summariser(), CompactionState(), rc, model_name="m", keep_recent_turns=1, seeds_first_keep_turns=0
    )
    assert first.spans_folded == 1
    assert [m.model_dump_json() for m in history if _is_replacement(m) and not _seeded(m)] == own_before

    # Nothing seeded is left to fold; the next pass takes the run's own.
    second = await run_tier3_fold(
        history, _Summariser(), CompactionState(), rc, model_name="m", keep_recent_turns=1, seeds_first_keep_turns=0
    )
    assert second.spans_folded == 1
    assert [m for m in history if _is_replacement(m) and not _seeded(m)] != own_before


@pytest.mark.asyncio
async def test_recovery_that_takes_a_seeded_question_quotes_it_too() -> None:
    rc = _rc()
    history = _rule_history(rc)

    await _manager(rc, None).force_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(history, rc, over=9_000),
        reactive=True,
    )

    assert not _alive(history, "RULE:")
    assert _RULE in _ledger_text(history)


# --- the ledger keeps this run's own values first -----------------------------


def _ledger_messages(history: list[Message]) -> list[Message]:
    return [m for m in history if is_ledger(m)]


def _crowded_history(rc: LoopConstants) -> tuple[list[Message], list[str]]:
    """Twelve long seeded questions, then eight rounds of this run's own, each with an id and a URL."""
    history = _seeded_turns(rc, turns=12, tokens=1_500)
    for k, idx in enumerate(i for i, m in enumerate(history) if m.role is MessageRole.user):
        history[idx] = _user(f"QUESTION-{k} " + _text(f"q{k}", 250, rc), seeded=True)
    ids = [f"00000000-0000-0000-0000-{n:012d}" for n in range(8)]
    history.append(_user("THE TASK of this run", seeded=False))
    for n, value in enumerate(ids):
        call, _result = _round(f"own-{n}", f"{_OWN_MARK}-{n}", 2_400, rc, seeded=False)
        body = f"result id {value} at https://own.example/item/{n}\n" + _text(f"{_OWN_MARK}-{n}", 2_400, rc)
        history.extend(
            [
                call,
                Message(
                    role=MessageRole.tool,
                    content_blocks=[ToolResultBlock(tool_call_id=f"own-{n}", content=body)],
                ),
            ]
        )
    return history, ids


@pytest.mark.asyncio
async def test_earlier_questions_do_not_push_this_runs_masked_values_out_of_the_ledger() -> None:
    rc = _rc()
    history, ids = _crowded_history(rc)

    await _routine(_manager(rc, None), history, rc, over=22_000)

    window = "".join(_blob(m) for m in history if not is_ledger(m))
    gone = [value for value in ids if value not in window]
    assert len(gone) >= 3, "the pass must have moved some of this run's own outputs out of the window"
    ledger = _ledger_text(history)
    assert all(value in ledger for value in gone)
    section = ledger[ledger.index("earlier runs of this session") : ledger.index("## The operator's words (")] if "## The operator's words (" in ledger else ledger
    assert "QUESTION-" in section, "the earlier questions are still quoted, in their own section"
    ledger_messages = _ledger_messages(history)
    assert len(ledger_messages) == 1 and not _seeded(ledger_messages[0])


@pytest.mark.asyncio
async def test_a_question_from_an_earlier_run_is_never_listed_as_the_newest_word() -> None:
    from protocore.runtime.context.ledger import ledger_from_history

    rc = _rc()
    seeded = _seeded_turns(rc, turns=2, tokens=3_000)
    seeded[0] = _user("OLD-RUN-Q0: use the staging database", seeded=True)
    seeded[4] = _user("OLD-RUN-Q1: use the staging database for everything", seeded=True)
    own = _own_run(rc, rounds=2, tokens=3_000)
    own += [_user("STEER: no, use the production replica from now on", seeded=False)]
    own += _round("own-x", "OWNMARK-x", 3_000, rc, seeded=False)
    own += [_user("STEER2: and write results to /data/out", seeded=False)]
    own += _round("own-y", "OWNMARK-y", 3_000, rc, seeded=False)
    own += _round("own-z", "OWNMARK-z", 3_000, rc, seeded=False)
    history = seeded + own
    state = CompactionState()
    manager = _manager(rc, None)
    await _routine(manager, history, rc, state=state, over=14_000)
    assert [q.text.split(":")[0] for q in ledger_from_history(history).operator] == ["OLD-RUN-Q0", "STEER", "STEER2"]

    await manager.force_compaction(
        history=history,
        compaction_state=state,
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(history, rc, over=9_000),
        reactive=True,
    )

    quotes = ledger_from_history(history).operator
    assert [q.text.split(":")[0] for q in quotes] == ["OLD-RUN-Q0", "OLD-RUN-Q1", "STEER", "STEER2"]
    assert [q.seeded for q in quotes] == [True, True, False, False]
    text = _ledger_text(history)
    assert text.index("OLD-RUN-Q1") < text.index("STEER:") < text.index("STEER2")


@pytest.mark.asyncio
async def test_a_ledger_with_nothing_of_this_run_is_seed_tagged_and_one_with_it_is_not() -> None:
    rc = _rc()
    # Seeded turns only past the kept tail: the pass reads nothing of the run's own.
    seeded_only = _seeded_turns(rc, turns=4, tokens=3_000)
    seeded_only[0] = _user(_RULE, seeded=True)
    seeded_only += [_user("THE TASK of this run", seeded=False), *_round("t", "TASKMARK", 200, rc, seeded=False)]
    await _manager(rc, None).force_compaction(
        history=seeded_only,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(seeded_only, rc, over=9_000),
        reactive=True,
    )
    ledgers = _ledger_messages(seeded_only)
    assert len(ledgers) == 1 and _seeded(ledgers[0]) and _RULE in ledgers[0].text
    assert next(m for m in seeded_only if not _seeded(m)).text == "THE TASK of this run"

    mixed = _seeded_turns(rc, turns=3) + _own_run(rc, rounds=3, tokens=3_000)
    mixed[0] = _user(_RULE, seeded=True)
    await _routine(_manager(rc, None), mixed, rc, over=12_000)
    ledgers = _ledger_messages(mixed)
    assert len(ledgers) == 1 and not _seeded(ledgers[0])


# --- the fold -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_fold_shows_the_summariser_an_earlier_runs_question_as_such() -> None:
    from protocore.runtime.context.compaction import run_tier3_fold

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1)
    history = _foldable_history(rc)
    summariser = _Summariser()

    await run_tier3_fold(
        history, summariser, CompactionState(), rc, model_name="m", keep_recent_turns=1, seeds_first_keep_turns=0
    )

    shown = " ".join(summariser.prompts)
    assert "[operator said, earlier run]" in shown and "[operator said]" not in shown


class _FailsOnSeeded(_Summariser):
    """A summariser that cannot answer for anything that carries the seed's marker."""

    async def complete_text(self, request: LLMRequest) -> LLMResponse:
        if any(_RULE in m.text or _SECOND.strip() in m.text for m in request.messages):
            raise RuntimeError("summariser unavailable")
        return await super().complete_text(request)


@pytest.mark.asyncio
async def test_a_seeded_span_that_cannot_be_folded_does_not_keep_the_runs_own_from_being_folded() -> None:
    from protocore.runtime.context.compaction import run_tier3_fold

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1)
    history = _foldable_history(rc)
    own_before = [m.model_dump_json() for m in history if _is_replacement(m) and not _seeded(m)]
    seeded_before = [m.model_dump_json() for m in history if _seeded(m)]

    result = await run_tier3_fold(
        history, _FailsOnSeeded(), CompactionState(), rc, model_name="m", keep_recent_turns=1, seeds_first_keep_turns=0
    )

    assert result.spans_folded == 1 and result.spans_attempted == 2
    assert [m.model_dump_json() for m in history if _seeded(m)] == seeded_before
    assert [m.model_dump_json() for m in history if _is_replacement(m) and not _seeded(m)] != own_before


def test_the_ledger_share_setting_is_documented_in_the_constant_itself() -> None:
    description = LoopConstants.model_fields["compaction_ledger_seeded_quote_share"].description or ""
    assert "earlier runs" in description and "first" in description


# --- the ledger is never fold material ---------------------------------------


def _history_with_a_seeded_ledger(rc: LoopConstants) -> list[Message]:
    from protocore.runtime.context.compaction import _wrap_compaction_summary
    from protocore.runtime.context.ledger import Ledger, ledger_message

    def summary(idx: int) -> Message:
        return Message(
            role=MessageRole.user,
            content_blocks=[TextBlock(text=_wrap_compaction_summary(f"s{idx}", f"step {idx} " * 700))],
            metadata={COMPACTION_SUMMARY_METADATA_KEY: True, **_SEED},
        )

    ledger = Ledger()
    ledger.absorb(
        [_user("EARLIER-RULE: never touch prod", seeded=True)],
        is_operator=lambda m: True,
        skip=lambda m: False,
    )
    carried = ledger_message(ledger, rc)
    assert carried is not None and _seeded(carried)
    return [
        summary(0),
        summary(1),
        summary(2),
        summary(3),
        carried,
        _user("SEED-Q4 question", seeded=True),
        _assistant("SEED-Q4 answer", seeded=True),
        _user("SEED-Q5 question", seeded=True),
        _assistant("SEED-Q5 answer", seeded=True),
        _user("THE TASK of this run", seeded=False),
        *_own_run(rc, rounds=2),
    ]


def test_a_seed_tagged_ledger_is_not_foldable_in_a_routine_pass_with_the_default_setting() -> None:
    from protocore.runtime.context.compaction import _fold_spans, _foldable_indices

    rc = _rc()
    assert rc.compaction_seeded_turns_first_enabled
    history = _history_with_a_seeded_ledger(rc)
    at = next(i for i, m in enumerate(history) if is_ledger(m))
    upper = len(history) - 2

    for kwargs in ({"seeds_first_keep_turns": 1}, {"seeds_first_keep_turns": 0}, {"compact_seeded_history": True}):
        assert at not in _foldable_indices(history, upper, rc, **kwargs)
        assert not any(start <= at < end for start, end in _fold_spans(history, upper, rc, **kwargs))
    # The seeded summaries around it are still material, so the fold has work.
    assert {0, 1, 2, 3} <= _foldable_indices(history, upper, rc, seeds_first_keep_turns=1)


@pytest.mark.asyncio
async def test_the_fold_never_shows_the_summariser_the_ledger_or_counts_it_as_freed() -> None:
    from protocore.runtime.context.compaction import run_tier3_fold
    from protocore.runtime.context.ledger import ledger_from_history

    rc = _rc(compaction_fold_min_messages=2, compaction_fold_min_tokens=1)
    history = _history_with_a_seeded_ledger(rc)
    ledger_before = next(m for m in history if is_ledger(m))
    summariser = _Summariser()

    result = await run_tier3_fold(
        history,
        summariser,
        CompactionState(),
        rc,
        model_name="m",
        keep_recent_turns=1,
        seeds_first_keep_turns=1,
        ledger=ledger_from_history(history),
    )

    assert result.spans_folded >= 1
    assert not any("EARLIER-RULE" in prompt for prompt in summariser.prompts)
    assert next(m for m in history if is_ledger(m)) is ledger_before
    ledger_tokens = estimate_message_tokens(ledger_before, rc)
    assert result.tokens_freed >= 0 and sum(estimate_message_tokens(m, rc) for m in history) > ledger_tokens


# --- an earlier run's plan on recovery ------------------------------------------


@pytest.mark.asyncio
async def test_recovery_leaves_the_latest_of_the_earlier_runs_plans_whichever_tier_absorbs_them() -> None:
    from protocore.contracts.tool_roles import ToolRole, ToolRoleMap
    from protocore.runtime.context.ledger import ledger_from_history

    rc = _rc()
    roles = ToolRoleMap({"plan": frozenset({ToolRole.records_plan})})

    def planned(call: str, todos: str) -> list[Message]:
        return [
            _user(f"{call} please continue", seeded=True),
            Message(
                role=MessageRole.assistant,
                content_blocks=[ToolUseBlock(tool_call_id=call, name="plan", arguments_json=json.dumps({"todos": todos}))],
                metadata=dict(_SEED),
            ),
            Message(
                role=MessageRole.tool,
                content_blocks=[ToolResultBlock(tool_call_id=call, content=_text(call, 3_000, rc))],
                metadata=dict(_SEED),
            ),
            _assistant(f"{call} answer", seeded=True),
        ]

    history = [
        *planned("first", "migrate db: in_progress; deploy: pending"),
        *planned("second", "migrate db: done; deploy: done"),
        *_own_run(rc, rounds=2, tokens=1_500),
    ]
    manager = ContextManager(rc=rc, blob_store=InMemoryBlobStore(), compaction_llm=None, tool_roles=roles)

    await manager.force_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=_overhead_for(history, rc, over=9_000),
        reactive=True,
    )

    held = ledger_from_history(history)
    assert len(held.earlier_open) == 1 and "deploy: done" in held.earlier_open[0]
    assert "deploy: pending" not in _ledger_text(history)


# --- the ledger message follows its state ---------------------------------------


def test_place_ledger_replaces_a_ledger_whose_state_changed_though_its_text_did_not() -> None:
    from protocore.runtime.context.compaction import place_ledger
    from protocore.runtime.context.ledger import Ledger, OperatorQuote

    rc = _rc()
    ledger = Ledger()
    ledger.operator = [OperatorQuote("RULE: keep to the plan", seeded=True)]
    ledger.own_content = True
    history = [_user("THE TASK of this run", seeded=False), _assistant("ok", seeded=False)]
    place_ledger(history, ledger, rc)
    first = next(m for m in history if is_ledger(m))

    place_ledger(history, ledger, rc)
    assert next(m for m in history if is_ledger(m)) is first  # nothing new: the same object

    # Something recorded that the rendering does not show.
    ledger.identifiers["x"] = ["id", 3, ""]
    ledger.identifiers.pop("x")
    ledger.seeded_dropped = 0
    ledger.files_seeded = 0
    ledger.plan_at = 5.0
    place_ledger(history, ledger, rc)
    second = next(m for m in history if is_ledger(m))
    assert second is not first and second.text == first.text
    assert second.metadata[LEDGER_METADATA_KEY]["plan_at"] == 5.0


@pytest.mark.asyncio
async def test_with_the_setting_off_the_ledger_still_reads_masked_seeded_outputs_as_earlier() -> None:
    """The setting orders the tiers; the ledger's seed handling does not depend on it."""
    rc = _rc(compaction_seeded_turns_first_enabled=False)
    big = Message(
        role=MessageRole.tool,
        content_blocks=[
            ToolResultBlock(
                tool_call_id="seed-call-0",
                content="served at https://earlier.example.test/run0/api\n" + _text(_SEED_MARK, 9_000, rc),
            )
        ],
        metadata=dict(_SEED),
    )
    seeded = [
        _user(f"{_SEED_MARK} question", seeded=True),
        Message(
            role=MessageRole.assistant,
            content_blocks=[ToolUseBlock(tool_call_id="seed-call-0", name="lookup", arguments_json="{}")],
            metadata=dict(_SEED),
        ),
        big,
        _assistant(f"{_SEED_MARK} answer", seeded=True),
    ]
    history = seeded + _own_run(rc, rounds=3, tokens=1_000)

    await _routine(_manager(rc, None), history, rc, over=12_000)

    ledgers = _ledger_messages(history)
    assert len(ledgers) == 1 and "https://earlier.example.test/run0/api" in ledgers[0].text
    assert _seeded(ledgers[0])


# --- depth: the order is seeds first, the amount is what the prompt is over by ---


def _three_seeded_turns(rc: LoopConstants) -> list[Message]:
    return _seeded_turns(rc, turns=3, tokens=5_000)


def _seed_answers() -> list[str]:
    return [f"{_SEED_MARK}-{n} answer" for n in range(3)]


@pytest.mark.asyncio
async def test_a_pass_that_is_satisfied_by_one_seeded_turn_leaves_the_later_ones_and_every_answer() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _three_seeded_turns(rc) + _own_run(rc, rounds=2)
    own_before = _own_results(history)
    llm = _Summariser()

    attempt = await _routine(_manager(rc, llm), history, rc, over=1_500)

    assert attempt.outcome in {"below_target", "below_trigger"}
    # The oldest seeded turn's tool exchange was condensed; nothing later was asked for.
    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    assert _alive(history, f"{_SEED_MARK}-1 detail")
    assert _alive(history, f"{_SEED_MARK}-2 detail")
    assert len(llm.prompts) == 1 and _SEED_MARK + "-0" in llm.prompts[0]
    # Every earlier answer and question is still there word for word, and so is this run's work.
    for answer in _seed_answers():
        assert any(m.role is MessageRole.assistant and m.text == answer for m in history), answer
    assert all(any(f"{_SEED_MARK}-{n} question" in m.text for m in history) for n in range(3))
    assert _own_results(history) == own_before
    _check_provenance(history)


@pytest.mark.asyncio
async def test_the_depth_does_not_depend_on_how_many_seeded_turns_there_are() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    shallow = _seeded_turns(rc, turns=3, tokens=5_000) + _own_run(rc, rounds=2)
    deep = _seeded_turns(rc, turns=6, tokens=5_000) + _own_run(rc, rounds=2)

    a = await _routine(_manager(rc, _Summariser()), shallow, rc, over=1_500)
    b = await _routine(_manager(rc, _Summariser()), deep, rc, over=1_500)

    assert a.tier2 is not None and b.tier2 is not None
    assert a.tier2.turns_summarised == b.tier2.turns_summarised


@pytest.mark.asyncio
async def test_seeded_turns_holding_the_prompt_at_the_trigger_do_not_stop_the_summariser() -> None:
    """The kept seeded turn and the overhead already fill the trigger: the older turns still go, first."""
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _seeded_turns(rc, turns=4, tokens=5_000) + _own_run(rc, rounds=2)
    trigger = derive_budgets(rc).compaction_trigger_tokens
    open_to_seeds_first = removable_indices(history, rc, seeds_first_keep_turns=1)
    held = sum(estimate_message_tokens(m, rc) for i, m in enumerate(history) if i not in open_to_seeds_first)
    llm = _Summariser()

    attempt = await _manager(rc, llm).run_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=trigger - held - 12_000,
    )

    assert attempt.fixed_tokens >= trigger
    assert llm.prompts, "the summariser was skipped although seeded turns were open to it"
    assert all(_OWN_MARK not in prompt for prompt in llm.prompts)
    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    assert _alive(history, f"{_SEED_MARK}-3 detail")
    assert attempt.prompt_after <= trigger


@pytest.mark.asyncio
async def test_a_floor_never_replaces_a_seeded_answer_with_a_digest() -> None:
    rc = _rc(compaction_seed_min_keep_turns=0)
    history = _three_seeded_turns(rc) + _own_run(rc, rounds=2)

    attempt = await _routine(_manager(rc, None), history, rc, over=8_000)

    assert attempt.floor is not None and attempt.floor.messages_dropped > 0
    for answer in _seed_answers():
        assert any(m.role is MessageRole.assistant and m.text == answer for m in history), answer
    _check_provenance(history)


def test_the_floor_reaches_a_seeded_answer_only_in_recovery() -> None:
    rc = _rc(compaction_seed_min_keep_turns=0)
    history = _three_seeded_turns(rc) + _own_run(rc, rounds=2)
    answers = {i for i, m in enumerate(history) if m.role is MessageRole.assistant and m.text in _seed_answers()}
    assert len(answers) == 3

    routine = removable_indices(history, rc, seeds_first_keep_turns=0)
    recovery = removable_indices(history, rc, compact_seeded_history=True)

    assert not answers & routine
    assert answers <= recovery


def test_narration_before_a_tool_call_is_not_an_answer_and_a_floor_may_take_it() -> None:
    rc = _rc(compaction_seed_min_keep_turns=0)
    history = _seeded_turns(rc, turns=1) + _own_run(rc, rounds=1)
    narration = Message(
        role=MessageRole.assistant, content_blocks=[TextBlock(text="NARRATION first look")], metadata=dict(_SEED)
    )
    history.insert(2, narration)

    routine = removable_indices(history, rc, seeds_first_keep_turns=0)

    assert 2 in routine
    assert 4 not in routine, "the answer of the turn is not removable"


@pytest.mark.asyncio
async def test_with_the_setting_off_a_routine_pass_leaves_every_seeded_message_and_aims_as_before() -> None:
    rc = _rc(compaction_seeded_turns_first_enabled=False)
    history = _three_seeded_turns(rc) + _own_run(rc, rounds=4)
    seeded_before = [m.model_dump_json() for m in history if _seeded(m)]
    removable = removable_indices(history, rc)
    manager = _manager(rc, _Summariser())

    attempt = await _routine(manager, history, rc, over=6_000)

    assert [m.model_dump_json() for m in history if _seeded(m) and not is_ledger(m)] == seeded_before
    assert not any(i in removable for i, m in enumerate(history[: len(seeded_before)]) if _seeded(m))
    # The target is the one the seeded turns being fixed part gives.
    fixed = attempt.fixed_tokens
    trigger = attempt.trigger_tokens
    ceiling = min(trigger, attempt.prompt_before)
    assert attempt.target_tokens == max(1, fixed + int(max(0, ceiling - fixed) * rc.compaction_target_ratio))


# --- depth, round two: the same aim whatever opened the pass, bounded answers ---


class _Rounds(_Summariser):
    """A summariser that counts how many batches of simultaneous calls it was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight = 0
        self.rounds = 0

    async def complete_text(self, request: LLMRequest) -> LLMResponse:
        if self.in_flight == 0:
            self.rounds += 1
        self.in_flight += 1
        try:
            await asyncio.sleep(0)
            return await super().complete_text(request)
        finally:
            self.in_flight -= 1


def _answer_turns(rc: LoopConstants, *, turns: int, answer_tokens: int, tool_tokens: int = 300) -> list[Message]:
    history: list[Message] = []
    for n in range(turns):
        mark = f"{_SEED_MARK}-{n}"
        history.append(_user(f"{mark} question", seeded=True))
        history.extend(_round(f"seed-call-{n}", mark, tool_tokens, rc, seeded=True))
        history.append(_assistant(_text(f"ANSWER-{n}", answer_tokens, rc), seeded=True))
    return history


def _answers_left(history: list[Message]) -> list[int]:
    return [
        n
        for n in range(8)
        if any(m.role is MessageRole.assistant and f"ANSWER-{n} " in m.text and not _is_replacement(m) for m in history)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("below", [200, 2_000])
async def test_a_pass_the_provider_count_opened_takes_the_depth_it_has_with_the_setting_off(below: int) -> None:
    """The estimate is under the trigger while the gate saw the prompt over it: the aim is the same either way."""

    async def run(enabled: bool) -> tuple[Any, list[Message], _Summariser]:
        rc = _rc(compaction_seeded_turns_first_enabled=enabled, compaction_seed_min_keep_turns=1)
        history = _seeded_turns(rc, turns=5, tokens=5_000) + _own_run(rc, rounds=3, tokens=2_500)
        llm = _Summariser()
        attempt = await _routine(_manager(rc, llm), history, rc, over=-below)
        return attempt, history, llm

    on, on_history, on_llm = await run(True)
    off, _off_history, off_llm = await run(False)

    assert on.prompt_before <= on.trigger_tokens
    assert on.target_tokens == off.target_tokens and on.fixed_tokens == off.fixed_tokens
    assert on.prompt_after <= on.target_tokens
    assert len(on_llm.prompts) == len(off_llm.prompts) == 1
    # One seeded turn was enough; the later ones are as they were, and the run's own work too.
    assert not _alive(on_history, f"{_SEED_MARK}-0 detail")
    assert all(_alive(on_history, f"{_SEED_MARK}-{n} detail") for n in range(1, 5))
    assert all(_alive(on_history, f"{_OWN_MARK}-{n} detail") for n in range(3))
    assert abs((on.prompt_before - on.prompt_after) - (off.prompt_before - off.prompt_after)) < 1_000


@pytest.mark.asyncio
async def test_a_pass_whose_fixed_part_is_the_seed_aims_a_margin_under_the_trigger() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    trigger = derive_budgets(rc).compaction_trigger_tokens
    assert rc.compaction_seeded_target_margin_ratio == 0.05

    async def aim(**overrides: Any) -> Any:
        rc = _rc(compaction_seed_min_keep_turns=1, **overrides)
        history = _seeded_turns(rc, turns=6, tokens=4_000) + _own_run(rc, rounds=2, tokens=1_500)
        open_without_seeds = removable_indices(history, rc)
        held = sum(estimate_message_tokens(m, rc) for i, m in enumerate(history) if i not in open_without_seeds)
        return await _manager(rc, _Summariser()).run_compaction(
            history=history,
            compaction_state=CompactionState(),
            tenant_id="tenant",
            model_name="model",
            overhead_tokens=trigger - held + 1_000,
        )

    default = await aim()
    flush = await aim(compaction_seeded_target_margin_ratio=0.0)

    assert default.fixed_tokens >= trigger
    assert default.target_tokens == trigger - int(trigger * 0.05)
    assert default.prompt_after <= default.target_tokens
    assert flush.target_tokens == trigger


def test_the_margin_is_a_fraction_of_the_trigger() -> None:
    for bad in (-0.1, 1.0):
        with pytest.raises(ValidationError):
            LoopConstants(compaction_seeded_target_margin_ratio=bad)


# --- answers are protected newest first, within a share of the window ---------


def test_the_answers_of_a_typical_seed_are_all_protected_by_default() -> None:
    """About 10k tokens of answers in a 49k window stay as they were said."""
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    history = _answer_turns(rc, turns=5, answer_tokens=2_000)
    answers = {
        i for i, m in enumerate(history) if m.role is MessageRole.assistant and "ANSWER-" in m.text
    }

    assert len(answers) == 5
    assert _seeded_answer_indices(history, rc) == answers


def test_answers_past_the_share_are_open_oldest_first() -> None:
    rc = _rc()
    history = _answer_turns(rc, turns=4, answer_tokens=7_000)
    answers = [i for i, m in enumerate(history) if m.role is MessageRole.assistant and "ANSWER-" in m.text]
    share = rc.compaction_seeded_answers_protected_share
    assert share == 0.25 and 2 * 7_000 < _WINDOW * share < 3 * 7_000

    assert _seeded_answer_indices(history, rc) == frozenset(answers[2:])
    assert _seeded_answer_indices(history, _rc(compaction_seeded_answers_protected_share=0.0)) == frozenset()
    assert _seeded_answer_indices(history, _rc(compaction_seeded_answers_protected_share=1.0)) == frozenset(answers)


def test_the_share_is_a_fraction_of_the_window() -> None:
    for bad in (-0.1, 1.1):
        with pytest.raises(ValidationError):
            LoopConstants(compaction_seeded_answers_protected_share=bad)


@pytest.mark.asyncio
async def test_a_routine_pass_over_a_seed_of_large_answers_ends_under_its_target() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _answer_turns(rc, turns=4, answer_tokens=7_000) + _own_run(rc, rounds=2, tokens=1_000)
    own_before = _own_results(history)
    trigger = derive_budgets(rc).compaction_trigger_tokens
    llm = _Summariser()

    attempt = await _routine(_manager(rc, llm), history, rc, over=3_000)

    assert attempt.fixed_tokens >= trigger, "the answers alone hold the fixed part at the trigger"
    assert attempt.target_tokens < trigger
    assert attempt.prompt_after <= attempt.target_tokens
    assert attempt.outcome == "below_target"
    # The oldest answer was summarised, the newer ones are as said (the newest turn's whole anyway), and this
    # run's work was not touched.
    assert _answers_left(history) == [1, 2, 3]
    assert _own_results(history) == own_before
    _check_provenance(history)


@pytest.mark.asyncio
async def test_a_forced_pass_over_a_seed_of_large_answers_ends_under_the_emergency_line() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _answer_turns(rc, turns=4, answer_tokens=7_000) + _own_run(rc, rounds=2, tokens=1_000)
    budgets = derive_budgets(rc)

    attempt = await _manager(rc, _Summariser()).force_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=budgets.compaction_emergency_tokens + 2_000 - estimate_history_tokens(history, rc),
    )

    assert attempt.prompt_after <= attempt.target_tokens <= budgets.compaction_trigger_tokens
    assert attempt.outcome == "below_target"
    assert attempt.prompt_after <= budgets.compaction_emergency_tokens
    assert 0 not in _answers_left(history) and 3 in _answers_left(history)


@pytest.mark.asyncio
async def test_a_pass_that_ends_above_the_trigger_is_not_reported_as_below_target() -> None:
    """The overhead alone is over the trigger: so is the target, and the label says so."""
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _answer_turns(rc, turns=4, answer_tokens=2_000) + _own_run(rc, rounds=2, tokens=1_000)
    trigger = derive_budgets(rc).compaction_trigger_tokens

    attempt = await _routine(_manager(rc, _Summariser()), history, rc, over=40_000)

    assert attempt.target_tokens >= trigger
    assert attempt.prompt_after > trigger
    assert attempt.outcome in {"above_trigger", "at_floor"}


# --- the answers a pass keeps are bounded by the room under the trigger -------


def test_the_answers_kept_are_bounded_by_the_room_a_pass_gives_them() -> None:
    rc = _rc()
    history = _answer_turns(rc, turns=4, answer_tokens=3_000)
    answers = [i for i, m in enumerate(history) if m.role is MessageRole.assistant and "ANSWER-" in m.text]
    assert _seeded_answer_indices(history, rc) == frozenset(answers)

    assert _seeded_answer_indices(history, rc, budget_tokens=0) == frozenset()
    assert _seeded_answer_indices(history, rc, budget_tokens=7_000) == frozenset(answers[2:])
    # The room never raises the share's own ceiling.
    assert _seeded_answer_indices(history, rc, budget_tokens=10**9) == frozenset(answers)


def _flagged(message: Message) -> Message:
    return message.model_copy(update={"metadata": {**message.metadata, SESSION_SEED_ANSWER_METADATA_KEY: True}})


def _marked(message: Message, value: bool) -> Message:
    return message.model_copy(update={"metadata": {**message.metadata, SESSION_SEED_ANSWER_METADATA_KEY: value}})


def _answer_rows(history: list[Message]) -> list[int]:
    return [i for i, m in enumerate(history) if m.role is MessageRole.assistant and "ANSWER-" in m.text]


@pytest.mark.parametrize("flagged", [False, True])
def test_an_answer_whose_question_was_removed_is_still_an_answer(flagged: bool) -> None:
    """Two answers side by side, after a floor pass took the operator messages between them."""
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    history = _answer_turns(rc, turns=3, answer_tokens=1_000)
    answers = _answer_rows(history)
    if flagged:
        history = [_flagged(m) if i in answers else m for i, m in enumerate(history)]
    assert _seeded_answer_indices(history, rc, keep_turns=1) == frozenset(answers[:2])

    # The questions and the tool rounds of the first two turns are gone.
    thinned = [history[answers[0]], history[answers[1]], *history[answers[1] + 1 :]]
    assert _answer_rows(thinned) == [0, 1, 5]
    if flagged:
        assert _seeded_answer_indices(thinned, rc, keep_turns=1) == frozenset({0, 1})
    else:
        # A history that carries no flag is read by structure: of two answers side by side
        # the older is narration, which is the rule a host that seeds its own history has always had.
        assert _seeded_answer_indices(thinned, rc, keep_turns=1) == frozenset({1})


def test_a_flagged_history_reads_the_flag_not_the_neighbours() -> None:
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    narration = _assistant(_text("NARRATION", 300, rc), seeded=True)
    answer = _flagged(_assistant(_text("ANSWER-0", 300, rc), seeded=True))
    unflagged_text = _assistant(_text("ANSWER-1", 300, rc), seeded=True)
    history = [_user("question", seeded=True), narration, unflagged_text, answer, _user("next", seeded=True)]

    assert _seeded_answer_indices(history, rc) == frozenset({3})
    # A flag on a message that is not seeded, or that is not an assistant's text, decides nothing.
    own = _flagged(_assistant(_text("ANSWER-2", 300, rc), seeded=False))
    assert _seeded_answer_indices([*history, own], rc) == frozenset({3})
    call = _round("c", "m", 10, rc, seeded=True)[0]
    assert _seeded_answer_indices([*history, _flagged(call)], rc) == frozenset({3})


def test_narration_the_seed_marked_in_a_turn_without_an_answer_is_not_an_answer() -> None:
    """A turn that ended in a tool round has no answer, and its narration is not one by being last."""
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    narration = _marked(_assistant(_text("NARRATION", 300, rc), seeded=True), False)
    answer = _marked(_assistant(_text("ANSWER-0", 300, rc), seeded=True), True)
    # In the words form the call and its result are gone and only the narration stands before the next user message.
    unanswered = [_user("q1", seeded=True), narration, _user("the task", seeded=False)]
    assert _seeded_answer_indices(unanswered, rc) == frozenset()
    # The same words without the mark read as an answer by structure, which is what a host's own seed has always had.
    bare = [_user("q1", seeded=True), _assistant(_text("NARRATION", 300, rc), seeded=True), _user("the task", seeded=False)]
    assert _seeded_answer_indices(bare, rc) == frozenset({1})
    # A marked answer in another turn is kept either way.
    both = [*unanswered[:2], _user("q2", seeded=True), answer, _user("the task", seeded=False)]
    assert _seeded_answer_indices(both, rc) == frozenset({3})
    # A mark on something that is not an assistant's text does not make the turn a marked one.
    call = _round("c", "m", 10, rc, seeded=True)[0]
    stray = [_user("q1", seeded=True), _marked(call, False), _assistant(_text("TEXT", 300, rc), seeded=True), _user("t", seeded=False)]
    assert _seeded_answer_indices(stray, rc) == frozenset({2})


def test_untagged_history_is_read_by_structure_as_it_always_was() -> None:
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    call, result = _round("c", "m", 50, rc, seeded=True)
    history = [
        _user("q", seeded=True),
        _assistant(_text("NARRATION", 200, rc), seeded=True),
        call,
        result,
        _assistant(_text("ANSWER-0", 200, rc), seeded=True),
        _assistant(_text("ANSWER-1", 200, rc), seeded=True),
    ]
    # Two text-only messages in a row: the first is followed by another seeded message, so it is narration.
    assert _seeded_answer_indices(history, rc) == frozenset({5})
    # An assistant text last in the history, and one before a user message, close their turn.
    assert _seeded_answer_indices([*history, _user("next", seeded=True)], rc) == frozenset({5})
    assert _seeded_answer_indices([*history[:5], _user("next", seeded=True)], rc) == frozenset({4})
    assert _seeded_answer_indices(history[:2], rc) == frozenset({1})
    # The next message is not seeded: the message before it is read as the answer.
    assert _seeded_answer_indices([*history[:5], _user("the task", seeded=False)], rc) == frozenset({4})


def test_a_flag_decides_in_its_own_turn_and_structure_in_the_others() -> None:
    """A host that adds its own seeded messages next to a core seed keeps their protection."""
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    call, result = _round("c", "m", 50, rc, seeded=True)
    history = [
        # a host-seeded turn, no flag: read by structure
        _user("host question", seeded=True),
        _assistant(_text("HOST-NARRATION", 200, rc), seeded=True),
        _assistant(_text("ANSWER-HOST", 200, rc), seeded=True),
        # a turn the core seed flagged: the flag decides, the neighbour does not
        _user("core question", seeded=True),
        _assistant(_text("CORE-NARRATION", 200, rc), seeded=True),
        call,
        result,
        _flagged(_assistant(_text("ANSWER-CORE", 200, rc), seeded=True)),
        _assistant(_text("CORE-UNFLAGGED", 200, rc), seeded=True),
        _user("the task", seeded=False),
    ]
    assert _seeded_answer_indices(history, rc) == frozenset({2, 7})
    # A flagged turn is not a switch for the whole history: the same host turn read alone gives the same answer.
    assert _seeded_answer_indices(history[:3], rc) == frozenset({2})
    # A compaction record where the second question stood does not start a turn: the two turns are one,
    # and its flag decides for both (the limit of reading a turn as a unit).
    record = Message(
        role=MessageRole.user,
        content_blocks=[TextBlock(text="<compacted-turn>digest</compacted-turn>")],
        metadata={**_SEED, COMPACTION_SUMMARY_METADATA_KEY: True},
    )
    merged = [*history[:3], record, *history[4:]]
    assert _seeded_answer_indices(merged, rc) == frozenset({7})


def test_an_answer_that_does_not_fit_is_skipped_and_older_smaller_ones_are_tried() -> None:
    rc = LoopConstants(model_context_window=49_152, compaction_keep_recent_turns=2)
    sizes = [700, 3_400, 2_500, 800]
    history: list[Message] = []
    for n, size in enumerate(sizes):
        history.append(_user(f"q{n}", seeded=True))
        history.append(_flagged(_assistant(_text(f"ANSWER-{n}", size, rc), seeded=True)))
    answers = _answer_rows(history)
    cost = [estimate_message_tokens(history[i], rc) for i in answers]
    # Room for the newest, then the 2.5k answer does not fit, the 3.4k one does not either, the oldest does.
    room = cost[3] + cost[0] + 200
    assert cost[2] > room - cost[3] and cost[1] > room - cost[3]

    assert _seeded_answer_indices(history, rc, budget_tokens=room) == frozenset({answers[3], answers[0]})
    # What stays the case: the newest are tried first, and none is kept past the room.
    assert _seeded_answer_indices(history, rc, budget_tokens=cost[3]) == frozenset({answers[3]})
    assert cost[0] < cost[3]
    assert _seeded_answer_indices(history, rc, budget_tokens=cost[3] - 1) == frozenset({answers[0]})
    assert _seeded_answer_indices(history, rc, budget_tokens=0) == frozenset()


@pytest.mark.asyncio
@pytest.mark.parametrize("overhead", [34_000, 38_000])
async def test_answers_do_not_hold_a_routine_pass_over_the_trigger_when_the_overhead_is_large(overhead: int) -> None:
    """Whole answers inside the share of the window, but no room left under the trigger for them."""
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _answer_turns(rc, turns=4, answer_tokens=3_800, tool_tokens=2_000) + _own_run(rc, rounds=6, tokens=2_500)
    trigger = derive_budgets(rc).compaction_trigger_tokens
    llm = _Summariser()
    answers = [i for i, m in enumerate(history) if m.role is MessageRole.assistant and "ANSWER-" in m.text]
    assert sum(estimate_message_tokens(history[i], rc) for i in answers) < _WINDOW * rc.compaction_seeded_answers_protected_share

    attempt = await _manager(rc, llm).run_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=overhead,
    )

    assert attempt.prompt_before > trigger
    assert llm.prompts, "the summariser was skipped"
    assert attempt.prompt_after <= trigger
    assert attempt.outcome in {"below_target", "below_trigger"}
    # Not every answer stayed: the room under the trigger did not hold them all, and the oldest went first.
    left = _answers_left(history)
    assert 3 in left and 0 not in left


# --- a forced pass works in the units of the measured prompt ------------------


def _shape(history: list[Message]) -> list[dict[str, Any]]:
    return [m.model_dump(mode="json", exclude={"created_at"}) for m in history]


async def _forced_under_the_trigger(rc: LoopConstants, *, measured: int | None) -> tuple[Any, list[Message], _Summariser]:
    history = _seeded_turns(rc, turns=6, tokens=5_000) + _own_run(rc, rounds=1, tokens=1_000)
    trigger = derive_budgets(rc).compaction_trigger_tokens
    llm = _Summariser()
    attempt = await _manager(rc, llm).force_compaction(
        history=history,
        compaction_state=CompactionState(),
        tenant_id="tenant",
        model_name="model",
        overhead_tokens=trigger - 1_000 - estimate_history_tokens(history, rc),
        measured_prompt_tokens=measured,
    )
    return attempt, history, llm


@pytest.mark.asyncio
async def test_a_forced_pass_the_provider_count_opened_frees_seeded_turns_though_the_estimate_is_under() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    budgets = derive_budgets(rc)
    measured = budgets.compaction_emergency_tokens + 2_000

    attempt, history, llm = await _forced_under_the_trigger(rc, measured=measured)

    assert attempt.prompt_before == measured
    assert attempt.prompt_after <= attempt.target_tokens <= budgets.compaction_trigger_tokens
    assert attempt.prompt_before - attempt.prompt_after >= measured - budgets.compaction_trigger_tokens
    assert llm.prompts
    assert not _alive(history, f"{_SEED_MARK}-0 detail")
    assert _alive(history, f"{_OWN_MARK}-0 detail")
    assert _alive(history, f"{_SEED_MARK}-5 detail")


@pytest.mark.asyncio
async def test_a_forced_pass_that_frees_nothing_says_so() -> None:
    """Without the measured count the estimate is under the trigger and no seeded turn is the pass's to take."""
    rc = _rc(compaction_seed_min_keep_turns=1)

    attempt, _history, llm = await _forced_under_the_trigger(rc, measured=None)

    assert attempt.tokens_after == attempt.tokens_before
    assert attempt.outcome == "unchanged"
    assert not llm.prompts


@pytest.mark.asyncio
async def test_a_measured_prompt_under_the_estimate_changes_nothing() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)

    plain, plain_history, _ = await _forced_under_the_trigger(rc, measured=None)
    lower, lower_history, _ = await _forced_under_the_trigger(rc, measured=plain.prompt_before - 3_000)

    assert (lower.target_tokens, lower.prompt_after, lower.outcome) == (
        plain.target_tokens,
        plain.prompt_after,
        plain.outcome,
    )
    assert _shape(lower_history) == _shape(plain_history)


@pytest.mark.asyncio
async def test_with_the_setting_off_the_measured_prompt_is_not_used() -> None:
    off = _rc(compaction_seeded_turns_first_enabled=False)

    plain, plain_history, _ = await _forced_under_the_trigger(off, measured=None)
    measured, measured_history, _ = await _forced_under_the_trigger(
        off, measured=derive_budgets(off).compaction_emergency_tokens + 2_000
    )

    assert (measured.target_tokens, measured.fixed_tokens, measured.prompt_before) == (
        plain.target_tokens,
        plain.fixed_tokens,
        plain.prompt_before,
    )
    assert _shape(measured_history) == _shape(plain_history)


# --- tier 2 sizes its batches by what a summary frees ------------------------


def test_a_summary_is_expected_to_cost_its_wrapper_and_its_output_budget() -> None:
    rc = _rc()
    small = _expected_summary_tokens("anchor", 600, rc)
    large = _expected_summary_tokens("anchor", 1_000_000, rc)

    assert small > rc.compaction_summary_min_output_tokens
    assert large > rc.compaction_summary_max_output_tokens
    assert large - small == rc.compaction_summary_max_output_tokens - rc.compaction_summary_min_output_tokens


@pytest.mark.asyncio
async def test_a_pass_owed_several_small_seeded_units_does_not_send_them_in_extra_rounds() -> None:
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _seeded_turns(rc, turns=12, tokens=600) + _own_run(rc, rounds=2, tokens=1_500)
    llm = _Rounds()

    attempt = await _routine(_manager(rc, llm), history, rc, over=2_000)

    assert attempt.prompt_after <= attempt.target_tokens
    assert all(_alive(history, f"{_OWN_MARK}-{n} detail") for n in range(2))
    assert len(llm.prompts) >= 8
    assert llm.rounds <= 3, (len(llm.prompts), llm.rounds)


@pytest.mark.asyncio
async def test_a_pass_owed_a_little_after_the_seeded_turns_does_not_summarise_a_whole_batch_of_the_runs_results() -> None:
    """The kept seeded turn is all that is left of the seed, so the owed tokens come from this run's own work."""
    rc = _rc(compaction_seed_min_keep_turns=1)
    history = _seeded_turns(rc, turns=1, tokens=2_000) + _own_run(rc, rounds=8, tokens=3_000)
    llm = _Rounds()

    attempt = await _routine(_manager(rc, llm), history, rc, over=500)

    assert attempt.prompt_after <= attempt.target_tokens
    assert 0 < len(llm.prompts) < rc.compaction_summariser_parallelism, len(llm.prompts)
    # The newest of this run's rounds were not sent to be summarised for a few thousand tokens.
    assert all(_alive(history, f"{_OWN_MARK}-{n} detail") for n in range(4, 8))


@pytest.mark.asyncio
async def test_with_the_setting_off_this_runs_summaries_go_out_in_whole_batches() -> None:
    rc = _rc(compaction_seeded_turns_first_enabled=False)
    history = _seeded_turns(rc, turns=1, tokens=2_000) + _own_run(rc, rounds=8, tokens=3_000)
    llm = _Rounds()

    await _routine(_manager(rc, llm), history, rc, over=500)

    assert len(llm.prompts) == rc.compaction_summariser_parallelism


@pytest.mark.asyncio
async def test_a_host_that_seeds_nothing_takes_no_notice_of_the_measured_prompt_or_sized_batches() -> None:
    async def run(measured: int | None) -> tuple[Any, list[Message], _Summariser]:
        rc = _rc()
        history = _own_run(rc, rounds=8, tokens=3_000)
        llm = _Summariser()
        trigger = derive_budgets(rc).compaction_trigger_tokens
        attempt = await _manager(rc, llm).run_compaction(
            history=history,
            compaction_state=CompactionState(),
            tenant_id="tenant",
            model_name="model",
            overhead_tokens=trigger + 500 - estimate_history_tokens(history, rc),
            measured_prompt_tokens=measured,
        )
        return attempt, history, llm

    plain, plain_history, plain_llm = await run(None)
    measured, measured_history, measured_llm = await run(derive_budgets(_rc()).compaction_emergency_tokens)

    assert (measured.target_tokens, measured.prompt_after) == (plain.target_tokens, plain.prompt_after)
    assert _shape(measured_history) == _shape(plain_history)
    # Whole batches, as without the setting: nothing here is sized to what is owed.
    assert len(plain_llm.prompts) == len(measured_llm.prompts) == _rc().compaction_summariser_parallelism

