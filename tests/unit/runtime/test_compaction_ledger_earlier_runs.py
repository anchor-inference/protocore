"""What an earlier run said does not crowd out this run's own values in the ledger.

A session seed carries the turns of earlier runs into the window, and a pass
that compacts them quotes their operator questions in the ledger. Those quotes
used to have first claim on the ledger's room, ahead of the identifiers, files
and errors recorded from this run's own tool outputs, and they were listed as
the newest words when they were absorbed after this run's steer. These tests
pin the repair at the ledger itself:

* earlier runs' quotes stand in a section of their own, ahead of this run's,
  within a bounded share of the budget that this run's values never have to
  give up;
* they are kept before this run's quotes whatever order they were absorbed in;
* what is read from a seeded message ranks behind this run's values;
* a ledger read only from seeded messages carries the seed tag, one that has
  anything of this run's does not, and a seeded ledger read back is earlier.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from protocore.contracts.runtime_constants import LoopConstants
from protocore.contracts.tool_roles import ToolRole, ToolRoleMap
from protocore.contracts.types import (
    OPERATOR_WORDS_METADATA_KEY,
    SESSION_HISTORY_SEED_METADATA_KEY,
    SESSION_SEED_MASK_METADATA_KEY,
    Message,
    MessageRole,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from protocore.runtime.context.ledger import (
    RANK_EARLIER,
    Ledger,
    OperatorQuote,
    is_ledger,
    ledger_from_history,
    ledger_message,
)
from protocore.runtime.token_counting import estimate_tokens

_SEED = {SESSION_HISTORY_SEED_METADATA_KEY: True}


def _user(text: str, *, seeded: bool) -> Message:
    return Message(role=MessageRole.user, content_blocks=[TextBlock(text=text)], metadata=dict(_SEED) if seeded else {})


def _absorb(ledger: Ledger, *messages: Message, roles: ToolRoleMap | None = None) -> None:
    kwargs = {"roles": roles} if roles is not None else {}
    ledger.absorb(
        messages,
        is_operator=lambda m: m.role is MessageRole.user,
        skip=lambda m: False,
        **kwargs,
    )


def _rc(**overrides: object) -> LoopConstants:
    return LoopConstants(model_context_window=32_000, **overrides)


def test_the_share_defaults_to_a_quarter_and_is_a_fraction() -> None:
    from pydantic import ValidationError

    assert LoopConstants().compaction_ledger_seeded_quote_share == 0.25
    for bad in (-0.1, 1.1):
        with pytest.raises(ValidationError):
            LoopConstants(compaction_ledger_seeded_quote_share=bad)


def test_an_earlier_runs_quote_is_kept_before_this_runs_whatever_the_absorb_order() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("STEER: use the production replica", seeded=False))
    _absorb(ledger, _user("OLD: use the staging database", seeded=True))
    _absorb(ledger, _user("STEER2: write to /data/out", seeded=False))
    _absorb(ledger, _user("OLD2: and keep the logs", seeded=True))

    assert [(q.text.split(":")[0], q.seeded) for q in ledger.operator] == [
        ("OLD", True),
        ("OLD2", True),
        ("STEER", False),
        ("STEER2", False),
    ]
    body = ledger.render(_rc())
    assert body.index("OLD2") < body.index("STEER2") and body.rindex("STEER2") > body.rindex("OLD2")


def test_words_the_operator_says_again_in_this_run_are_this_runs() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("use the staging database", seeded=True))
    _absorb(ledger, _user("use the staging database", seeded=False))
    assert [q.seeded for q in ledger.operator] == [False]
    # And the other way round the earlier copy adds nothing.
    _absorb(ledger, _user("use the staging database", seeded=True))
    assert [q.seeded for q in ledger.operator] == [False]


def test_a_passage_said_again_counts_where_it_was_said_last() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("rule A", seeded=True), _user("rule B", seeded=True), _user("rule A", seeded=True))
    assert [q.text for q in ledger.operator] == ["rule B", "rule A"]
    _absorb(ledger, _user("step one", seeded=False), _user("step two", seeded=False), _user("step one", seeded=False))
    assert [q.text for q in ledger.operator] == ["rule B", "rule A", "step two", "step one"]


def test_the_state_bounds_earlier_runs_quotes_and_counts_the_ones_it_dropped() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("THIS RUN", seeded=False))
    for n in range(20):
        _absorb(ledger, _user(f"EARLIER {n}", seeded=True))
    seeded = [q for q in ledger.operator if q.seeded]
    assert len(seeded) == 12 and seeded[-1].text == "EARLIER 19"
    assert ledger.seeded_dropped == 8 and ledger.operator_dropped == 0
    assert ledger.operator[-1].text == "THIS RUN"


def test_earlier_runs_quotes_in_their_own_section_cannot_take_more_than_their_share() -> None:
    rc = _rc(compaction_ledger_seeded_quote_min_tokens=0)
    ledger = Ledger()
    question = "an earlier question " + "with many words of detail. " * 60
    for n in range(10):
        _absorb(ledger, _user(f"EARLIER-{n} {question}", seeded=True))
    _absorb(ledger, _user("THIS-RUN steer: use the replica", seeded=False))

    body = ledger.render(rc)

    assert "## The operator's words in earlier runs" in body
    assert "THIS-RUN steer: use the replica" in body
    section = body[body.index("## The operator's words in earlier runs") : body.index("## The operator's words (")]
    assert "from earlier runs omitted for room" in section
    assert estimate_tokens(section, rc) <= ledger.budget(rc) * rc.compaction_ledger_seeded_quote_share + 4


def test_this_runs_values_keep_their_room_when_earlier_questions_are_many() -> None:
    rc = _rc()
    ledger = Ledger()
    question = "an earlier question " + "with many words of detail. " * 60
    for n in range(12):
        _absorb(ledger, _user(f"EARLIER-{n} {question}", seeded=True))
    own = [
        Message(
            role=MessageRole.tool,
            content_blocks=[
                ToolResultBlock(
                    tool_call_id=f"c{n}",
                    content=f"result id 00000000-0000-0000-0000-{n:012d} at https://own.example/item/{n}\nplain line",
                )
            ],
        )
        for n in range(30)
    ]
    _absorb(ledger, *own)

    body = ledger.render(rc)

    for n in range(30):
        assert f"00000000-0000-0000-0000-{n:012d}" in body
        assert f"https://own.example/item/{n}" in body


def test_with_a_share_of_zero_earlier_runs_quotes_are_left_out_of_the_message() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("EARLIER question", seeded=True), _user("THIS RUN steer", seeded=False))
    body = ledger.render(_rc(compaction_ledger_seeded_quote_share=0.0))
    assert "EARLIER question" not in body and "THIS RUN steer" in body


def test_a_quote_that_does_not_fit_is_cut_with_a_marker_not_silently() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("EARLIER " + "word " * 4_000, seeded=True))
    body = ledger.render(_rc())
    assert "more characters of the operator's words — full text in the session transcript" in body


def test_what_is_read_from_a_seeded_message_ranks_behind_this_runs_values() -> None:
    ledger = Ledger()
    roles = ToolRoleMap({"edit": frozenset({ToolRole.edits_path})})
    own = Message(
        role=MessageRole.assistant,
        content_blocks=[
            TextBlock(text="serving at 10.0.0.5:8443"),
            ToolUseBlock(tool_call_id="o1", name="edit", arguments_json=json.dumps({"path": "/work/own.py"})),
        ],
    )
    old = Message(
        role=MessageRole.assistant,
        content_blocks=[
            TextBlock(text="serving at 10.0.0.9:9999"),
            ToolUseBlock(tool_call_id="s1", name="edit", arguments_json=json.dumps({"path": "/work/old.py"})),
        ],
        metadata=dict(_SEED),
    )
    failed = Message(
        role=MessageRole.tool,
        content_blocks=[ToolResultBlock(tool_call_id="s1", content="old failure", is_error=True)],
        metadata=dict(_SEED),
    )
    own_failed = Message(
        role=MessageRole.tool,
        content_blocks=[ToolResultBlock(tool_call_id="o1", content="own failure", is_error=True)],
    )
    _absorb(ledger, own, own_failed, roles=roles)
    _absorb(ledger, old, failed, roles=roles)

    assert ledger.identifiers["10.0.0.5:8443"][1] < ledger.identifiers["10.0.0.9:9999"][1] == RANK_EARLIER
    assert list(ledger.files) == ["/work/old.py", "/work/own.py"]
    assert ledger.errors == ["edit: old failure", "edit: own failure"]


def test_an_earlier_runs_plan_does_not_replace_the_one_on_record() -> None:
    ledger = Ledger()
    roles = ToolRoleMap({"plan": frozenset({ToolRole.records_plan})})
    own = Message(
        role=MessageRole.assistant,
        content_blocks=[ToolUseBlock(tool_call_id="p1", name="plan", arguments_json=json.dumps({"step": "own step"}))],
    )
    old = Message(
        role=MessageRole.assistant,
        content_blocks=[ToolUseBlock(tool_call_id="p0", name="plan", arguments_json=json.dumps({"step": "old step"}))],
        metadata=dict(_SEED),
    )
    _absorb(ledger, own, roles=roles)
    _absorb(ledger, old, roles=roles)
    assert len(ledger.open_items) == 1 and "own step" in ledger.open_items[0]


def test_a_question_asked_in_an_earlier_run_is_labelled_and_listed_after_this_runs() -> None:
    ledger = Ledger()
    roles = ToolRoleMap({"ask": frozenset({ToolRole.asks_user})})

    def ask(call: str, text: str, seeded: bool) -> Message:
        return Message(
            role=MessageRole.assistant,
            content_blocks=[ToolUseBlock(tool_call_id=call, name="ask", arguments_json=json.dumps({"q": text}))],
            metadata=dict(_SEED) if seeded else {},
        )

    _absorb(ledger, ask("a1", "own question", False), roles=roles)
    _absorb(ledger, ask("a0", "old question", True), roles=roles)
    assert [item.split(": ")[1] for item in ledger.open_items] == ["own question"]
    assert [item.split(": ")[1] for item in ledger.earlier_open] == ["old question"]
    shown = ledger.render(_rc())
    assert shown.index("own question") < shown.index("(earlier run) asked the operator: old question")


def test_the_state_round_trips_the_seeded_flag_and_reads_an_old_one_as_this_runs() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("old", seeded=True), _user("new", seeded=False))
    again = Ledger.from_dict(ledger.to_dict())
    assert [(q.text, q.seeded) for q in again.operator] == [("old", True), ("new", False)]
    assert again.own_content is True

    legacy = {"operator": [{"text": "x", "source": "", "label": ""}, "bare"], "operator_dropped": 2}
    old = Ledger.from_dict(legacy)
    assert [q.seeded for q in old.operator] == [False, False]
    assert old.own_content is True and old.operator_dropped == 2


def test_a_ledger_read_only_from_seeded_messages_is_tagged_as_seeded() -> None:
    rc = _rc()
    seeded_only = Ledger()
    _absorb(seeded_only, _user("EARLIER", seeded=True))
    message = ledger_message(seeded_only, rc)
    assert message is not None and message.metadata.get(SESSION_HISTORY_SEED_METADATA_KEY) is True

    mixed = Ledger()
    _absorb(mixed, _user("EARLIER", seeded=True), _user("THIS RUN", seeded=False))
    message = ledger_message(mixed, rc)
    assert message is not None and SESSION_HISTORY_SEED_METADATA_KEY not in message.metadata


def test_a_ledger_a_seed_carried_in_is_read_back_as_an_earlier_runs() -> None:
    rc = _rc()
    previous = Ledger()
    _absorb(previous, _user("LAST RUN steer", seeded=False))
    previous.operator_dropped = 3
    previous.identifiers["abc-123"] = ["id", 0, "abc-123 line"]
    carried = ledger_message(previous, rc)
    assert carried is not None and not carried.metadata.get(SESSION_HISTORY_SEED_METADATA_KEY)
    carried = carried.model_copy(update={"metadata": {**carried.metadata, **_SEED}})
    assert is_ledger(carried)

    read = ledger_from_history([carried])

    assert [(q.text, q.seeded) for q in read.operator] == [("LAST RUN steer", True)]
    assert read.seeded_dropped == 3 and read.operator_dropped == 0
    assert read.identifiers["abc-123"][1] == RANK_EARLIER
    assert read.own_content is False
    assert OperatorQuote("x", seeded=True).to_dict()["seeded"] is True


# --- the room an earlier run's words are owed -----------------------------------


def _own_values(count: int) -> Message:
    """One tool output with ``count`` URLs of this run's own."""
    return Message(
        role=MessageRole.tool,
        content_blocks=[
            ToolResultBlock(
                tool_call_id="own",
                content="\n".join(f"fetched https://example.test/own/{n:04d}/resource" for n in range(count)),
            )
        ],
    )


@pytest.mark.parametrize("own", [10, 40, 80, 200])
def test_an_earlier_runs_quote_never_vanishes_without_a_word_however_many_values_this_run_has(own: int) -> None:
    rc = _rc()
    ledger = Ledger()
    _absorb(ledger, _user("RULE: only books after 2015", seeded=True), _own_values(own))

    for budget in (700, 1_000, 1_310):
        body = ledger.render(rc, budget_tokens=budget)
        assert "earlier runs of this session" in body
        assert "RULE: only books after 2015" in body or "from earlier runs omitted for room" in body
        assert estimate_tokens(body, rc) <= budget


def test_an_omission_line_names_the_quotes_that_did_not_fit_in_a_full_ledger() -> None:
    rc = _rc()
    ledger = Ledger()
    _absorb(
        ledger,
        *(_user(f"RULE-{n}: " + "keep to the agreed scope " * 20, seeded=True) for n in range(5)),
        _own_values(120),
    )

    body = ledger.render(rc, budget_tokens=600)

    assert "from earlier runs omitted for room" in body
    assert "full text in" in body and "the session transcript" in body
    assert estimate_tokens(body, rc) <= 600


def test_with_no_share_for_earlier_runs_nothing_is_reserved_for_them() -> None:
    rc = _rc(compaction_ledger_seeded_quote_share=0.0)
    ledger = Ledger()
    _absorb(ledger, _user("RULE: only books after 2015", seeded=True), _own_values(5))
    assert "earlier runs" not in ledger.render(rc)


# --- which plan stands ----------------------------------------------------------

_ROLES = ToolRoleMap({"plan": frozenset({ToolRole.records_plan}), "ask": frozenset({ToolRole.asks_user})})
_NOON = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def _plan(text: str, *, seeded: bool, minute: int, call: str = "p") -> Message:
    return Message(
        role=MessageRole.assistant,
        content_blocks=[ToolUseBlock(tool_call_id=f"{call}{minute}", name="plan", arguments_json=json.dumps({"todos": text}))],
        metadata=dict(_SEED) if seeded else {},
        created_at=_NOON + timedelta(minutes=minute),
    )


@pytest.mark.parametrize("newest_first", [False, True])
def test_the_later_of_two_earlier_runs_plans_stands_whichever_is_absorbed_first(newest_first: bool) -> None:
    ledger = Ledger()
    old = _plan("migrate db: in_progress; deploy: pending", seeded=True, minute=1)
    new = _plan("migrate db: done; deploy: done", seeded=True, minute=2)
    for message in (new, old) if newest_first else (old, new):
        _absorb(ledger, message, roles=_ROLES)

    assert len(ledger.earlier_open) == 1 and "deploy: done" in ledger.earlier_open[0]
    assert ledger.open_items == []
    shown = ledger.render(_rc())
    assert "(earlier run) plan (plan)" in shown and "deploy: pending" not in shown


@pytest.mark.parametrize("own_first", [False, True])
def test_this_runs_plan_stands_over_an_earlier_runs_whichever_is_absorbed_first(own_first: bool) -> None:
    ledger = Ledger()
    own = _plan("own step", seeded=False, minute=5)
    old = _plan("old step", seeded=True, minute=9)  # a later clock must not let it win
    for message in (own, old) if own_first else (old, own):
        _absorb(ledger, message, roles=_ROLES)

    assert [("own step" in item) for item in ledger.open_items] == [True]
    assert ledger.earlier_open == []


def test_the_later_of_two_of_this_runs_plans_stands_whichever_is_absorbed_first() -> None:
    ledger = Ledger()
    _absorb(ledger, _plan("second", seeded=False, minute=3), roles=_ROLES)
    _absorb(ledger, _plan("first", seeded=False, minute=1), roles=_ROLES)
    assert len(ledger.open_items) == 1 and "second" in ledger.open_items[0]


def test_the_plans_survive_the_state_round_trip_and_a_read_back_as_earlier() -> None:
    ledger = Ledger()
    _absorb(ledger, _plan("own step", seeded=False, minute=2), roles=_ROLES)
    again = Ledger.from_dict(ledger.to_dict())
    assert again.open_items == ledger.open_items and again.plan_at == ledger.plan_at

    carried = ledger_message(ledger, _rc())
    assert carried is not None
    carried = carried.model_copy(update={"metadata": {**carried.metadata, **_SEED}})
    read = ledger_from_history([carried])
    assert read.open_items == [] and len(read.earlier_open) == 1 and "own step" in read.earlier_open[0]
    # What a seed carried in does not displace the plan this run records.
    this_run = Ledger()
    _absorb(this_run, _plan("newer own", seeded=False, minute=7), roles=_ROLES)
    read.merge(this_run)
    assert [("newer own" in item) for item in read.open_items] == [True] and read.earlier_open == []


def test_a_questions_only_ledger_is_merged_behind_the_plan_already_held() -> None:
    held = Ledger()
    _absorb(held, _plan("the plan", seeded=False, minute=1), roles=_ROLES)
    newer = Ledger()
    newer.open_items = ["asked the operator: which one?"]
    held.merge(newer)
    assert len(held.open_items) == 2 and "the plan" in held.open_items[0]


# --- order and size of what an earlier run recorded -----------------------------


def test_an_earlier_runs_failures_asks_and_files_keep_their_time_order() -> None:
    ledger = Ledger()
    roles = ToolRoleMap({"ask": frozenset({ToolRole.asks_user}), "edit": frozenset({ToolRole.edits_path})})
    turns = []
    for n in (1, 2, 3):
        turns.append(
            Message(
                role=MessageRole.assistant,
                content_blocks=[
                    ToolUseBlock(tool_call_id=f"e{n}", name="edit", arguments_json=json.dumps({"path": f"/work/old{n}.py"})),
                    ToolUseBlock(tool_call_id=f"q{n}", name="ask", arguments_json=json.dumps({"q": f"question {n}"})),
                ],
                metadata=dict(_SEED),
            )
        )
        turns.append(
            Message(
                role=MessageRole.tool,
                content_blocks=[ToolResultBlock(tool_call_id=f"e{n}", content=f"failure {n}", is_error=True)],
                metadata=dict(_SEED),
            )
        )
    _absorb(ledger, *turns, roles=roles)

    assert ledger.errors == ["edit: failure 1", "edit: failure 2", "edit: failure 3"]
    assert [item.split(": ")[1] for item in ledger.earlier_open] == ["question 1", "question 2", "question 3"]
    assert list(ledger.files) == ["/work/old1.py", "/work/old2.py", "/work/old3.py"]
    body = ledger.render(_rc())
    assert body.index("old3.py") < body.index("old2.py") < body.index("old1.py")


def test_trimming_drops_an_earlier_runs_oldest_entries_first_and_never_this_runs() -> None:
    import protocore.runtime.context.ledger as module

    ledger = Ledger()
    own = Message(
        role=MessageRole.tool,
        content_blocks=[ToolResultBlock(tool_call_id="o", content="own failure", is_error=True)],
    )
    _absorb(ledger, own)
    for n in range(module._MAX_ERRORS + 5):
        ledger._error(f"edit: old {n:03d}", seeded=True)
        ledger._touch(f"/work/old{n:03d}.py", "edited", seeded=True)

    assert ledger.errors[-1] == "tool: own failure" and len(ledger.errors) == module._MAX_ERRORS
    assert ledger.errors[0] == "edit: old 006" and ledger.errors_seeded == module._MAX_ERRORS - 1
    assert ledger.files_seeded == len(ledger.files)

    ledger._touch("/work/old030.py", "edited")  # this run touched one of them too
    assert list(ledger.files)[-1] == "/work/old030.py" and ledger.files_seeded == len(ledger.files) - 1
    ledger._error("edit: old 030")
    assert ledger.errors[-1] == "edit: old 030" and ledger.errors_seeded == module._MAX_ERRORS - 2
    ledger._error("edit: old 031", seeded=True)  # already held as an earlier entry
    assert ledger.errors.count("edit: old 031") == 1

    again = Ledger.from_dict(ledger.to_dict())
    assert (again.errors_seeded, again.files_seeded) == (ledger.errors_seeded, ledger.files_seeded)
    merged = Ledger()
    merged.merge(again)
    assert (merged.errors, merged.errors_seeded, list(merged.files)) == (ledger.errors, ledger.errors_seeded, list(ledger.files))


def test_the_persisted_state_holds_a_bounded_amount_of_earlier_runs_quote_text() -> None:
    import protocore.runtime.context.ledger as module

    ledger = Ledger()
    _absorb(
        ledger,
        *(_user(f"LONG-{n}: " + "x" * 40_000, seeded=True) for n in range(15)),
        _user("STEER: this run", seeded=False),
    )

    stored = sum(len(q["text"]) for q in ledger.to_dict()["operator"] if q["seeded"])
    assert stored <= module._MAX_SEEDED_OPERATOR_CHARS + 40_100
    kept = [q.text.split(":")[0] for q in ledger.operator if q.seeded]
    assert kept == ["LONG-14"]  # the newest is always kept
    assert ledger.seeded_dropped == 14
    assert "14 message(s)" in ledger.render(_rc()) or "omitted for room" in ledger.render(_rc())

    small = Ledger()
    _absorb(small, *(_user(f"RULE-{n}: " + "y" * 5_000, seeded=True) for n in range(12)))
    assert sum(len(q.text) for q in small.operator) <= module._MAX_SEEDED_OPERATOR_CHARS
    assert [q.text.split(":")[0] for q in small.operator][-1] == "RULE-11"


def test_chained_saved_ledgers_do_not_double_count_what_they_dropped() -> None:
    rc = _rc()
    first = Ledger()
    _absorb(first, _user("RUN ONE", seeded=False))
    first.operator_dropped = 33
    first.compacted_messages = 40
    first_message = ledger_message(first, rc)
    assert first_message is not None
    # The next run read the first back as earlier, then saved a ledger that
    # already holds its counts.
    second = ledger_from_history([first_message.model_copy(update={"metadata": {**first_message.metadata, **_SEED}})])
    _absorb(second, _user("RUN TWO", seeded=False))
    second_message = ledger_message(second, rc)
    assert second_message is not None
    assert second.seeded_dropped == 33

    history = [
        message.model_copy(update={"metadata": {**message.metadata, **_SEED}})
        for message in (first_message, second_message)
    ]
    read = ledger_from_history(history)

    assert read.seeded_dropped == 33
    assert read.operator_dropped == 0
    assert read.compacted_messages == second.compacted_messages


# --- the seed's own masks are not values ------------------------------------


def _masked_seed_turn(rc: LoopConstants, *, error: bool = False) -> list[Message]:
    """An earlier turn as the session seed carries it: its long tool output replaced by a mask."""
    from protocore.runtime.context.session_seed import default_masking_rule, mask_turn

    body = "Cite: record r-17 https://example.org/r-17\n" + "plain filler line of the original output. " * 400
    turn = [
        Message(role=MessageRole.user, content_blocks=[TextBlock(text="look it up")]),
        Message(
            role=MessageRole.assistant,
            content_blocks=[ToolUseBlock(tool_call_id="m1", name="LookupTool", arguments_json="{}")],
        ),
        Message(
            role=MessageRole.tool,
            content_blocks=[ToolResultBlock(tool_call_id="m1", content=body, is_error=error)],
        ),
        Message(role=MessageRole.assistant, content_blocks=[TextBlock(text="done")]),
    ]
    masked = mask_turn(turn, rc, default_masking_rule(rc))
    return [message.model_copy(update={"metadata": dict(_SEED)}) for message in masked]


def test_a_seed_mask_is_what_the_seed_writes_and_the_ledger_reads_it_as_one() -> None:
    from protocore.runtime.wire_format import parse_seed_mask

    masked = _masked_seed_turn(_rc())
    block = masked[2].content_blocks[0]
    assert isinstance(block, ToolResultBlock) and block.content.startswith("[Output of LookupTool from an earlier turn,")
    assert block.metadata[SESSION_SEED_MASK_METADATA_KEY] is True
    mask = parse_seed_mask(block.content)
    assert mask is not None and not mask.reported_error
    assert not any("from an earlier turn" in line or "characters:" in line for line in mask.lines)
    assert "Cite: record r-17 https://example.org/r-17" in mask.lines
    assert parse_seed_mask("an ordinary output") is None
    assert parse_seed_mask("see [Output of X from an earlier turn, 5 characters, not in this context.]") is None
    flagged = _masked_seed_turn(_rc(), error=True)[2].content_blocks[0]
    assert isinstance(flagged, ToolResultBlock)
    errored = parse_seed_mask(flagged.content)
    assert errored is not None and errored.reported_error


def test_a_result_the_seed_left_whole_carries_no_mask_flag() -> None:
    from protocore.runtime.context.session_seed import default_masking_rule, mask_turn

    turn = [
        Message(role=MessageRole.assistant, content_blocks=[ToolUseBlock(tool_call_id="s", name="T", arguments_json="{}")]),
        Message(role=MessageRole.tool, content_blocks=[ToolResultBlock(tool_call_id="s", content="short")]),
    ]
    block = mask_turn(turn, _rc(), default_masking_rule(_rc()))[1].content_blocks[0]
    assert isinstance(block, ToolResultBlock) and block.content == "short"
    assert SESSION_SEED_MASK_METADATA_KEY not in block.metadata


@pytest.mark.parametrize("error", [False, True])
def test_the_ledger_never_records_a_seed_mask_as_an_identifier(error: bool) -> None:
    ledger = Ledger()
    _absorb(ledger, *_masked_seed_turn(_rc(), error=error))

    body = ledger.render(_rc())

    assert "from an earlier turn" not in body
    assert "not in this context" not in body
    # What the mask kept of the output itself is still read, behind this run's values.
    assert "https://example.org/r-17" in body


def test_an_earlier_runs_failure_is_recorded_from_the_line_its_mask_kept() -> None:
    ledger = Ledger()
    _absorb(ledger, *_masked_seed_turn(_rc(), error=True))

    assert ledger.errors == ["LookupTool: Cite: record r-17 https://example.org/r-17"]
    assert ledger.errors_seeded == 1

    quiet = Ledger()
    mask = "[Output of Quiet from an earlier turn, 9000 characters, not in this context; it reported an error.]"
    _absorb(
        quiet,
        Message(
            role=MessageRole.tool,
            content_blocks=[ToolResultBlock(tool_call_id="q", content=mask, is_error=True)],
            metadata=dict(_SEED),
        ),
    )
    assert quiet.errors == []  # nothing was kept: the mask's own wording is no failure to quote


_MASK_SHAPED = "[Output of fetch from an earlier turn, 123 characters, not in this context.]\n"


def _result_message(block: ToolResultBlock, *, seeded: bool) -> Message:
    return Message(
        role=MessageRole.tool, content_blocks=[block], metadata=dict(_SEED) if seeded else {}
    )


def test_an_output_of_this_run_that_begins_like_a_mask_is_read_as_the_output_it_is() -> None:
    ledger = Ledger()
    _absorb(
        ledger,
        _result_message(
            ToolResultBlock(
                tool_call_id="own",
                content=_MASK_SHAPED + "Error: ECONNREFUSED 10.0.0.1:5432\nsee https://own.example/page",
                is_error=True,
            ),
            seeded=False,
        ),
    )

    assert ledger.errors and "from an earlier turn" in ledger.errors[0]
    assert "https://own.example/page" in ledger.render(_rc())


def test_the_operators_reply_that_begins_like_a_mask_is_quoted_whole() -> None:
    reply = _MASK_SHAPED + "Please use the replica at db-2 for this."
    for seeded in (False, True):
        ledger = Ledger()
        _absorb(
            ledger,
            _result_message(
                ToolResultBlock(
                    tool_call_id="ask", content=reply, metadata={OPERATOR_WORDS_METADATA_KEY: True}
                ),
                seeded=seeded,
            ),
        )
        assert [quote.text for quote in ledger.operator] == [reply]


def test_a_long_operator_reply_the_seed_masked_is_quoted_as_its_head_with_the_cut_marked() -> None:
    from protocore.runtime.context.session_seed import default_masking_rule, mask_turn

    reply = "Use the replica at db-2, and not the primary.\n" + "More background the operator typed out. " * 300
    turn = [
        Message(role=MessageRole.user, content_blocks=[TextBlock(text="which database?")]),
        Message(
            role=MessageRole.assistant,
            content_blocks=[ToolUseBlock(tool_call_id="ask1", name="AskUser", arguments_json="{}")],
        ),
        Message(
            role=MessageRole.tool,
            content_blocks=[
                ToolResultBlock(tool_call_id="ask1", content=reply, metadata={OPERATOR_WORDS_METADATA_KEY: True})
            ],
        ),
        Message(role=MessageRole.assistant, content_blocks=[TextBlock(text="understood")]),
    ]
    masked = mask_turn(turn, _rc(), default_masking_rule(_rc()))
    block = masked[2].content_blocks[0]
    assert isinstance(block, ToolResultBlock) and "from an earlier turn" in block.content, "the seed did not mask it"
    ledger = Ledger()
    _absorb(ledger, *(m.model_copy(update={"metadata": dict(_SEED)}) for m in masked))

    (quote,) = (q for q in ledger.operator if q.label)
    assert quote.seeded and quote.label == "reply to AskUser"
    assert quote.text.startswith("Use the replica at db-2, and not the primary.")
    assert "from an earlier turn" not in quote.text and "It began with" not in quote.text
    assert quote.text.endswith(f"[cut here: the reply was {len(reply)} characters long, and only the part above is kept]")
    assert "db-2" in ledger.render(_rc())


def test_an_operator_reply_the_seed_left_whole_is_quoted_whole() -> None:
    ledger = Ledger()
    reply = "Use the replica at db-2."
    _absorb(
        ledger,
        _result_message(
            ToolResultBlock(tool_call_id="ask", content=reply, metadata={OPERATOR_WORDS_METADATA_KEY: True}),
            seeded=True,
        ),
    )
    assert [quote.text for quote in ledger.operator] == [reply]


def test_a_seeded_output_written_before_the_mark_is_still_read_by_its_shape() -> None:
    ledger = Ledger()
    unmarked = [
        message.model_copy(
            update={
                "content_blocks": [
                    block.model_copy(update={"metadata": {}}) if isinstance(block, ToolResultBlock) else block
                    for block in message.content_blocks
                ]
            }
        )
        for message in _masked_seed_turn(_rc())
    ]
    _absorb(ledger, *unmarked)
    assert "from an earlier turn" not in ledger.render(_rc())


def test_a_mask_with_nothing_kept_adds_nothing_to_the_ledger() -> None:
    ledger = Ledger()
    mask = "[Output of Quiet from an earlier turn, 9000 characters, not in this context.]"
    _absorb(
        ledger,
        Message(
            role=MessageRole.tool,
            content_blocks=[ToolResultBlock(tool_call_id="q", content=mask)],
            metadata=dict(_SEED),
        ),
    )
    assert dict(ledger.identifiers) == {} and ledger.errors == []


def test_a_run_that_compacts_masked_seeded_turns_has_no_mask_text_in_its_ledger() -> None:
    ledger = Ledger()
    for _ in range(3):
        _absorb(ledger, *_masked_seed_turn(_rc()))
    assert "Output of" not in ledger.render(_rc())


# --- a floor in tokens for earlier runs' questions --------------------------


def test_the_floor_defaults_to_the_ledgers_own_minimum_and_may_be_zero() -> None:
    from pydantic import ValidationError

    assert LoopConstants().compaction_ledger_seeded_quote_min_tokens == 1_000
    assert LoopConstants(compaction_ledger_seeded_quote_min_tokens=0).compaction_ledger_seeded_quote_min_tokens == 0
    with pytest.raises(ValidationError):
        LoopConstants(compaction_ledger_seeded_quote_min_tokens=-1)


def _earlier_question() -> str:
    return ("EARLIER-QUESTION " + "which journals carry the 2019 issues of the regional review, and who edits them? " * 18).strip()


def test_an_earlier_question_of_fifteen_hundred_characters_fits_the_default_ledger() -> None:
    question = _earlier_question()
    assert 1_400 < len(question) < 1_800
    rc = LoopConstants(model_context_window=49_152)
    assert Ledger().budget(rc) == 1_000
    ledger = Ledger()
    _absorb(ledger, _user(question, seeded=True), _user("THIS-RUN steer: use the replica", seeded=False))

    body = ledger.render(rc)

    assert question in body
    assert "omitted for room" not in body


def test_a_cyrillic_question_of_a_thousand_two_hundred_characters_fits_the_default_ledger() -> None:
    question = ("ПРОШЛЫЙ-ВОПРОС " + "какие выпуски журнала вышли в прошлом году и кто их редактировал? " * 18).strip()
    assert 1_100 < len(question) < 1_400
    rc = LoopConstants(model_context_window=49_152)
    ledger = Ledger()
    _absorb(ledger, _user(question, seeded=True))

    assert question in ledger.render(rc)


def test_a_cyrillic_question_of_twenty_four_hundred_characters_fits_the_default_ledger() -> None:
    """About 890 tokens: more than a floor of 600 would let through, within the ledger's 1,000."""
    question = ("ПРОШЛЫЙ-ВОПРОС " + "какие выпуски журнала вышли в прошлом году и кто их редактировал? " * 36).strip()
    assert 2_300 < len(question) < 2_500
    assert question not in _render_earlier(question, LoopConstants(model_context_window=49_152, compaction_ledger_seeded_quote_min_tokens=600))
    rc = LoopConstants(model_context_window=49_152)
    ledger = Ledger()
    _absorb(ledger, _user(question, seeded=True))

    body = ledger.render(rc)

    assert question in body
    assert "omitted for room" not in body


def _render_earlier(question: str, rc: LoopConstants) -> str:
    ledger = Ledger()
    _absorb(ledger, _user(question, seeded=True))
    return ledger.render(rc)


def test_a_question_longer_than_the_ledgers_room_is_cut_and_the_cut_is_marked() -> None:
    question = ("ДЛИННЫЙ-ВОПРОС " + "какие выпуски журнала вышли в прошлом году и кто их редактировал? " * 60).strip()
    rc = LoopConstants(model_context_window=49_152)
    ledger = Ledger()
    _absorb(ledger, _user(question, seeded=True))

    body = ledger.render(rc)

    assert question not in body
    assert "more characters" in body


def test_without_the_floor_the_same_question_is_named_and_not_shown() -> None:
    rc = LoopConstants(model_context_window=49_152, compaction_ledger_seeded_quote_min_tokens=0)
    ledger = Ledger()
    _absorb(ledger, _user(_earlier_question(), seeded=True))

    body = ledger.render(rc)

    assert _earlier_question() not in body


def test_the_floor_does_not_reserve_room_this_runs_values_need() -> None:
    rc = LoopConstants(model_context_window=49_152)
    ledger = Ledger()
    _absorb(ledger, _user(_earlier_question(), seeded=True))
    own = [
        Message(
            role=MessageRole.tool,
            content_blocks=[
                ToolResultBlock(
                    tool_call_id=f"c{n}",
                    content=f"result id 00000000-0000-0000-0000-{n:012d} at https://own.example/item/{n}\nplain line",
                )
            ],
        )
        for n in range(30)
    ]
    _absorb(ledger, *own)

    body = ledger.render(rc)

    for n in range(30):
        assert f"https://own.example/item/{n}" in body
    assert estimate_tokens(body, rc) <= ledger.budget(rc) + 8


def test_a_share_of_zero_still_leaves_earlier_questions_out_whatever_the_floor() -> None:
    ledger = Ledger()
    _absorb(ledger, _user("EARLIER question", seeded=True), _user("THIS RUN steer", seeded=False))
    body = ledger.render(LoopConstants(model_context_window=49_152, compaction_ledger_seeded_quote_share=0.0))
    assert "EARLIER question" not in body and "THIS RUN steer" in body
