"""The compaction ledger: facts that leave the window are carried by code.

A summary is a model's account of what happened, and a model rounds, merges,
paraphrases and — under pressure — substitutes a plausible value for the one
it was shown. The values a later turn needs exactly (a port, a path, an id, a
timestamp, the operator's own wording of a rule) are therefore not left to it.
Whenever compaction takes something out of the window — masks a tool output,
summarises a span, folds summaries, drops a span at the floor — the same pass
reads the outgoing messages and records, by code:

* the operator's words, verbatim and whole — the turns the operator typed, and
  the replies a host marks as the operator's although they arrive as a tool
  result or inside a runtime note (:data:`OPERATOR_WORDS_METADATA_KEY`);
* the files the agent read, wrote or edited, by the tool's declared role;
* identifiers and exact values of recognisable shape — URLs, paths, UUIDs,
  hashes, timestamps, versions, host:port pairs, handles, id-shaped tokens;
* the tool calls that failed, with the first line of what they said;
* the latest plan the agent recorded and the questions it asked.

The ledger is ONE user-role message, tagged :data:`LEDGER_METADATA_KEY`, that
holds its own structured state in that metadata. Every pass rebuilds it from
that state plus what the pass removed, renders it within its budget and puts
it back at the boundary between the compacted past and the raw present. It is
never shown to the summariser — a record that is rewritten by a model on every
fold compounds its errors — and no tier compacts it.

What the ledger does not try to be. Recognising a value by its shape is not
understanding it: a count ("19 shards") or a name has no shape, and those stay
the summary's job. A shape that also matches noise (every timestamp in a log)
is taken only from the places where noise is rare — the operator's turns, the
agent's own text and its tool arguments — and from tool outputs only the
shapes that are rarely noise (URLs, UUIDs, absolute paths, host:port pairs,
version tags). Past its budget the oldest and lowest-ranked entries go first,
and the operator's words last of all: every other section gives up its room
before a quote is touched, and a quote that still cannot fit is cut with a
marker that says how much is missing and where the whole text is kept.

What an earlier run said is not what this run's operator says. Quotes (and the
identifiers, files and errors) that come from messages a session seed carried
in from earlier runs are recorded as such: the quotes get a section of their
own with a bounded share of the budget, the rest rank behind this run's
values, and a ledger built from nothing but seeded messages is itself tagged
as seeded, so the run's persistence leaves it out like the messages it was
read from. This run's own values always have first claim on the room, except
for the heading of the earlier quotes' section and the one line that says how
many of them are not shown and where they are: those are set aside first, so an
earlier run's words are quoted or named however full the ledger is. Earlier
runs' failures, questions and files keep their time order and are shown after
this run's; of two plans the later one stands, whichever a pass met first, and
an earlier run's never replaces this run's.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

from protocore.contracts.runtime_constants import LoopConstants
from protocore.contracts.tool_roles import (
    EMPTY_TOOL_ROLE_MAP,
    ToolArgumentSlot,
    ToolRole,
    ToolRoleMap,
)
from protocore.contracts.types import (
    COMPACTION_LEDGER_METADATA_KEY,
    OPERATOR_WORDS_METADATA_KEY,
    SESSION_HISTORY_SEED_METADATA_KEY,
    SESSION_SEED_MASK_METADATA_KEY,
    Message,
    MessageRole,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from protocore.runtime.token_counting import estimate_tokens
from protocore.runtime.tool_arguments import string_argument
from protocore.runtime.wire_format import SeedMask, is_compacted_placeholder, parse_seed_mask

LEDGER_METADATA_KEY: Final[str] = COMPACTION_LEDGER_METADATA_KEY
"""On the ledger message: its structured state, from which it is rebuilt."""

_OPEN_TAG: Final[str] = "<compaction-ledger>"
_CLOSE_TAG: Final[str] = "</compaction-ledger>"

#: Bounds on the structured state, so the metadata cannot grow without limit on
#: a session that compacts for days. Rendering has its own, smaller, budget.
_MAX_OPERATOR: Final[int] = 40
#: Of those, the most that may be quotes carried in from earlier runs: they sit
#: in the state of a ledger the run persists, and the transcript already holds
#: their text.
_MAX_SEEDED_OPERATOR: Final[int] = 12
#: And the most characters those quotes may hold in all: the persisted state
#: of a ledger that has this run's content carries them, and a long seeded
#: session must not make every later run re-store it. Past it the oldest are
#: dropped and counted, which the rendered ledger names with a pointer to the
#: transcript; the newest is always kept, so one very long question still
#: leaves its head. A fixed cap, about four times what the default budget
#: gives them (6,000 tokens x 0.25 share ≈ 6 k characters); raising
#: ``compaction_ledger_max_tokens`` or the share does not raise it, and quotes
#: past it are still counted and named in the omission line.
_MAX_SEEDED_OPERATOR_CHARS: Final[int] = 32_000
_MAX_FILES: Final[int] = 120
_MAX_IDENTIFIERS: Final[int] = 600
_MAX_ERRORS: Final[int] = 40
_MAX_OPEN: Final[int] = 30

#: The least room, in tokens, worth spending on the head of a quote that has to
#: be cut. Below it the marker would be most of what is shown, and the quote is
#: listed as omitted, with where it is kept, instead.
_OPERATOR_CUT_MIN_TOKENS: Final[int] = 48
#: Where a quote's full text is, when the pass that recorded it kept no copy of
#: its own: the host's transcript is the other copy (see the contract, clause 9).
_TRANSCRIPT_SOURCE: Final[str] = "the session transcript"
_ERROR_LINE_MAX_CHARS: Final[int] = 240
_OPEN_ITEM_MAX_CHARS: Final[int] = 400
#: How an open item that records a plan begins; a question put to the operator
#: begins otherwise. Which of the two a list holds decides which plan stands.
_PLAN_PREFIX: Final[str] = "plan ("
#: How an item recorded from an earlier run is marked where it is shown.
_EARLIER_ITEM_LABEL: Final[str] = "(earlier run) "
_IDENTIFIER_MAX_CHARS: Final[int] = 200
_DISTINCT_LINES_READ: Final[int] = 24
_CONTEXT_MAX_CHARS: Final[int] = 120

#: Rank of a source: lower survives longer when the budget is short. What the
#: operator said first; then what the agent stated and what a tool output said
#: once; last the agent's own call arguments, which are mostly the paths and
#: patterns already listed under the files it touched, and the looser shapes
#: of a tool output.
RANK_OPERATOR: Final[int] = 0
RANK_STATED: Final[int] = 1
RANK_CALL: Final[int] = 2
#: Whatever is read from a message an earlier run produced ranks behind this
#: run's own values, whatever it was in the run that wrote it.
RANK_EARLIER: Final[int] = 3

_SHAPES: Final[tuple[tuple[str, re.Pattern[str], bool], ...]] = (
    # kind, pattern, taken from tool outputs too
    ("url", re.compile(r"\bhttps?://[^\s'\"<>)\]}`,]+"), True),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), True),
    ("host:port", re.compile(r"\b(?:\d{1,3}(?:\.\d{1,3}){3}|[A-Za-z][A-Za-z0-9.-]*):\d{2,5}\b"), True),
    ("version", re.compile(r"(?<![\w.])v\d+(?:\.\d+){1,3}(?:[-+][0-9A-Za-z.-]+)?\b|(?<![\w.])\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?\b"), True),
    ("path", re.compile(r"(?<![\w/.~-])(?:~|\.{1,2})?/(?:[\w.@+-]+/)*[\w.@+-]+"), True),
    ("timestamp", re.compile(
        r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2}|\s?UTC)?)?"
        r"|\b\d{1,2}:\d{2}\s?UTC\b"
    ), False),
    ("hash", re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{7,64}\b"), False),
    ("handle", re.compile(r"(?<![\w@.])@[A-Za-z][\w.-]*\w"), False),
    ("domain", re.compile(r"\b(?:[a-z0-9-]+\.){2,}[a-z]{2,10}\b"), False),
    ("file", re.compile(r"(?<![\w/.-])[\w-]+(?:/[\w.@+-]+)*\.[A-Za-z][A-Za-z0-9]{0,7}\b"), False),
    ("id", re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+\b"), False),
    ("number", re.compile(r"(?<![\w.:/-])\d{4,6}(?![\w.:/-])"), False),
)

#: What a file name ends in; a "domain" that ends in one of these is a file.
_FILE_SUFFIXES: Final[frozenset[str]] = frozenset(
    "py md json txt toml yaml yml ts tsx js jsx sh log cfg ini lock csv sql html css go rs java kt c h cpp rb php xml".split()
)

_PATH_KEYS: Final[tuple[str, ...]] = ("path", "file_path", "filepath", "file", "filename", "target")

_ROLE_ACTIONS: Final[tuple[tuple[ToolRole, str], ...]] = (
    (ToolRole.writes_path, "wrote"),
    (ToolRole.appends_path, "appended"),
    (ToolRole.edits_path, "edited"),
    (ToolRole.finalizes_path, "finalized"),
    (ToolRole.reads_path, "read"),
    (ToolRole.searches_workspace, "searched"),
)


def _holds_plan(items: Sequence[str]) -> bool:
    return any(item.startswith(_PLAN_PREFIX) for item in items)


def _merge_items(held: list[str], held_at: float, incoming: list[str], incoming_at: float) -> tuple[list[str], float]:
    """Open items after ``incoming``, the newer, joins ``held``.

    A plan replaces the list, unless the held plan was recorded later; items
    that are only questions are added behind what is held.
    """
    if not incoming:
        return held, held_at
    if _holds_plan(incoming):
        if _holds_plan(held) and incoming_at < held_at:
            return held, held_at
        return list(incoming), incoming_at
    return (held + [item for item in incoming if item not in held])[-_MAX_OPEN:], held_at


def _clip(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters at a line, else a word, boundary."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    for boundary in ("\n", " "):
        at = head.rfind(boundary)
        if at >= limit // 2:
            return head[:at].rstrip() + " …"
    return head.rstrip() + " …"


def _is_noise(kind: str, value: str) -> bool:
    if kind == "number":
        number = int(value)
        return 1900 <= number <= 2100
    if kind == "domain":
        return value.rsplit(".", 1)[-1] in _FILE_SUFFIXES
    if kind == "id":
        return not any(ch.isdigit() for ch in value) or len(value) < 5
    if kind == "path":
        return value.count("/") < 2 and not value.startswith(("~/", "./", "../"))
    if kind == "file":
        return "." not in value.rsplit("/", 1)[-1] or value.rsplit(".", 1)[-1].isdigit()
    return False


def extract_identifiers(text: str, *, from_tool_output: bool) -> list[tuple[str, str]]:
    """``(kind, value)`` pairs of recognisable shape in ``text``, in order of appearance.

    A value matched by an earlier, more specific shape is not reported again
    by a looser one (a URL's path is not also a path).
    """
    found: list[tuple[int, int, str, str]] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern, in_output in _SHAPES:
        if from_tool_output and not in_output:
            continue
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < t_end and end > t_start for t_start, t_end in taken):
                continue
            value = match.group(0).rstrip(".,;:)]}'\"")
            if len(value) < 3 or len(value) > _IDENTIFIER_MAX_CHARS or _is_noise(kind, value):
                continue
            taken.append((start, end))
            found.append((start, end, kind, value))
    found.sort()
    return [(kind, value) for _start, _end, kind, value in found]


_SIGNATURE_RE: Final[re.Pattern[str]] = re.compile(r"\b[0-9a-fA-F]{6,}\b|[0-9]+")


def distinct_lines(text: str, *, limit: int) -> list[str]:
    """The lines of a tool output that are unlike its other lines, at most ``limit``.

    A line's shape is the line with every number and hex run replaced; lines
    whose shape occurs once in the output are its distinct lines. Log lines,
    listings and progress output repeat a handful of shapes, so what is left
    is what the output said only once: a setting, a header, an error, a
    result. Lines carrying a value of recognisable shape come first. This is
    what a masked output keeps in its placeholder, and what the ledger reads
    from a tool output — the rest of the output is where noise lives.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return []
    shapes: dict[str, int] = {}
    for line in lines:
        shape = _SIGNATURE_RE.sub("#", line)
        shapes[shape] = shapes.get(shape, 0) + 1
    distinct = [line for line in lines if shapes[_SIGNATURE_RE.sub("#", line)] == 1]
    if len(distinct) == len(lines) and len(lines) > limit:
        # Nothing repeats — prose or a file body — so "distinct" says nothing;
        # prefer the lines that carry values.
        distinct = [line for line in lines if extract_identifiers(line, from_tool_output=False)] or distinct
    valued = [line for line in distinct if extract_identifiers(line, from_tool_output=False)]
    rest = [line for line in distinct if line not in valued]
    return [_clip(line, _ERROR_LINE_MAX_CHARS) for line in (valued + rest)[:limit]]


def _context(line: str, value: str) -> str:
    """The line a value stood on, cut to a window around it at word boundaries."""
    line = " ".join(line.split())
    if len(line) <= _CONTEXT_MAX_CHARS:
        return line
    at = max(0, line.find(value))
    half = max(0, (_CONTEXT_MAX_CHARS - len(value)) // 2)
    start = max(0, at - half)
    end = min(len(line), at + len(value) + half)
    if start > 0:
        space = line.find(" ", start)
        start = space + 1 if 0 <= space < at else start
    if end < len(line):
        space = line.rfind(" ", at + len(value), end)
        end = space if space > 0 else end
    return ("… " if start > 0 else "") + line[start:end] + (" …" if end < len(line) else "")


def _tool_action(name: str, roles: ToolRoleMap) -> str:
    held = roles.roles_of(name)
    for role, action in _ROLE_ACTIONS:
        if role in held:
            return action
    return "touched"


def _arguments(block: ToolUseBlock) -> dict[str, Any]:
    try:
        parsed = json.loads(block.arguments_json or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _path_argument(arguments: dict[str, Any], roles: ToolRoleMap) -> str:
    value = string_argument(arguments, ToolArgumentSlot.path, roles=roles)
    if value:
        return value
    for key in _PATH_KEYS:
        candidate = arguments.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return _clip(line.strip(), _ERROR_LINE_MAX_CHARS)
    return ""


def _masked_reply_cut_note(characters: int) -> str:
    """The line that ends a quote of a reply the seed carried in cut."""
    return f"[cut here: the reply was {characters} characters long, and only the part above is kept]"


@dataclass(frozen=True, slots=True)
class OperatorQuote:
    """One passage of the operator's, whole, and where it can be read again.

    ``source`` names the copy kept when the passage left the window — the blob
    of the span it stood in, or of the tool output it was — and is empty when
    the pass kept none; the host's transcript is then the copy. ``label`` says
    what the passage answered when that is not self-evident (``reply to
    AskUser``) and is empty for a turn the operator typed. ``seeded`` marks a
    passage that stood in a message a session seed carried in from an earlier
    run: it is listed apart from this run's and never ahead of them.
    """

    text: str
    source: str = ""
    label: str = ""
    seeded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "source": self.source, "label": self.label, "seeded": self.seeded}

    @classmethod
    def from_value(cls, value: Any) -> OperatorQuote | None:
        if isinstance(value, dict):
            text = str(value.get("text") or "")
            return (
                cls(text, str(value.get("source") or ""), str(value.get("label") or ""), value.get("seeded") is True)
                if text
                else None
            )
        # A ledger written before quotes carried their source stored the bare
        # text, and such ledgers sit in persisted histories that are resumed.
        return cls(str(value)) if value else None


def operator_words(message: Message, *, is_operator: Callable[[Message], bool]) -> list[str]:
    """The passages of ``message`` that are the operator's, each whole.

    :data:`OPERATOR_WORDS_METADATA_KEY` on the message decides when a host set
    it; otherwise a user turn ``is_operator`` accepts is the operator's in
    full. A tool result marked as the operator's reply is read by
    :meth:`Ledger.absorb_result`, not here.
    """
    marked = message.metadata.get(OPERATOR_WORDS_METADATA_KEY)
    if marked is False:
        return []
    if isinstance(marked, list):
        return [passage.strip() for passage in marked if isinstance(passage, str) and passage.strip()]
    if marked is True or (message.role is MessageRole.user and is_operator(message)):
        text = message.text.strip()
        return [text] if text else []
    return []


def _cut_to_tokens(text: str, room_tokens: int, rc: LoopConstants) -> str:
    """The longest head of ``text`` within ``room_tokens``, ended at a line, else a word, boundary."""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimate_tokens(text[:middle], rc) <= room_tokens:
            low = middle
        else:
            high = middle - 1
    head = text[:low]
    for boundary in ("\n", " "):
        at = head.rfind(boundary)
        if at >= low // 2:
            return head[:at].rstrip()
    return head.rstrip()


@dataclass(slots=True)
class Ledger:
    """The structured state behind the ledger message."""

    operator: list[OperatorQuote] = field(default_factory=list)
    operator_dropped: int = 0
    """Quotes that fell out of the state at :data:`_MAX_OPERATOR`, oldest first.

    Counted so the rendered ledger can say they existed and where they are,
    rather than let the oldest instructions vanish without a word. Counts this
    run's quotes only; see :attr:`seeded_dropped`."""
    seeded_dropped: int = 0
    """The same for quotes carried in from earlier runs."""
    files: dict[str, str] = field(default_factory=dict)
    """Path → last action; insertion order is recency (re-seen moves to the end)."""
    identifiers: dict[str, list[Any]] = field(default_factory=dict)
    """Value → ``[kind, rank]``; insertion order is recency."""
    files_seeded: int = 0
    """How many of the first entries of :attr:`files` an earlier run recorded;
    they are older than every other entry."""
    errors: list[str] = field(default_factory=list)
    errors_seeded: int = 0
    """The same for :attr:`errors`: that many leading entries are an earlier run's."""
    open_items: list[str] = field(default_factory=list)
    """This run's plan and the questions it asked, oldest first."""
    plan_at: float = 0.0
    """When the plan in :attr:`open_items` was recorded (the message's time)."""
    earlier_open: list[str] = field(default_factory=list)
    """An earlier run's plan and questions, oldest first. Never shown ahead of
    this run's, and dropped when this run records a plan of its own."""
    earlier_plan_at: float = 0.0
    compacted_messages: int = 0
    own_content: bool = False
    """Whether anything in the state was read from a message this run produced.

    False for a ledger built only from seeded messages: the message that
    carries it is then tagged as seeded, and the run does not persist it."""

    # -- state ---------------------------------------------------------------

    def is_empty(self) -> bool:
        return not (
            self.operator
            or self.files
            or self.identifiers
            or self.errors
            or self.open_items
            or self.earlier_open
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": [quote.to_dict() for quote in self.operator],
            "operator_dropped": self.operator_dropped,
            "seeded_dropped": self.seeded_dropped,
            "own_content": self.own_content,
            "files": dict(self.files),
            "files_seeded": self.files_seeded,
            "identifiers": {key: list(value) for key, value in self.identifiers.items()},
            "errors": list(self.errors),
            "errors_seeded": self.errors_seeded,
            "open_items": list(self.open_items),
            "plan_at": self.plan_at,
            "earlier_open": list(self.earlier_open),
            "earlier_plan_at": self.earlier_plan_at,
            "compacted_messages": self.compacted_messages,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Ledger:
        if not isinstance(data, dict):
            return cls()
        identifiers: dict[str, list[Any]] = {}
        for key, value in (data.get("identifiers") or {}).items():
            if isinstance(value, list) and len(value) >= 2:
                context = str(value[2]) if len(value) > 2 else ""
                identifiers[str(key)] = [str(value[0]), int(value[1]), context]
        files = {str(k): str(v) for k, v in (data.get("files") or {}).items()}
        errors = [str(x) for x in data.get("errors") or []]
        return cls(
            operator=[q for q in (OperatorQuote.from_value(x) for x in data.get("operator") or []) if q is not None],
            operator_dropped=int(data.get("operator_dropped") or 0),
            seeded_dropped=int(data.get("seeded_dropped") or 0),
            # A ledger written before the flag existed was persisted, so it
            # was this run's.
            own_content=data.get("own_content", True) is not False,
            files=files,
            files_seeded=min(len(files), max(0, int(data.get("files_seeded") or 0))),
            identifiers=identifiers,
            errors=errors,
            errors_seeded=min(len(errors), max(0, int(data.get("errors_seeded") or 0))),
            open_items=[str(x) for x in data.get("open_items") or []],
            plan_at=float(data.get("plan_at") or 0.0),
            earlier_open=[str(x) for x in data.get("earlier_open") or []],
            earlier_plan_at=float(data.get("earlier_plan_at") or 0.0),
            compacted_messages=int(data.get("compacted_messages") or 0),
        )

    def as_earlier_run(self) -> None:
        """Re-read this state as what an earlier run recorded.

        A ledger a session seed carried in was an earlier run's own; for the
        run reading it now its quotes are earlier ones, and its values rank
        behind whatever this run records.
        """
        self.operator = [replace(quote, seeded=True) for quote in self.operator]
        self.seeded_dropped += self.operator_dropped
        self.operator_dropped = 0
        for entry in self.identifiers.values():
            entry[1] = max(int(entry[1]), RANK_EARLIER)
        self.files_seeded = len(self.files)
        self.errors_seeded = len(self.errors)
        if _holds_plan(self.open_items):
            self.earlier_plan_at = self.plan_at
        self.earlier_open = (self.earlier_open + self.open_items)[-_MAX_OPEN:]
        self.open_items = []
        self.plan_at = 0.0
        self.own_content = False

    def merge(self, other: Ledger) -> None:
        """Fold another ledger's state in, ``other`` being the newer."""
        # Each persisted ledger was built by merging the one before it, so the
        # counters of a later one already include an earlier one's: take the
        # larger, never the sum.
        self.operator_dropped = max(self.operator_dropped, other.operator_dropped)
        self.seeded_dropped = max(self.seeded_dropped, other.seeded_dropped)
        self.own_content = self.own_content or other.own_content
        for quote in other.operator:
            self._add_operator(quote)
        for index, (path, action) in enumerate(other.files.items()):
            self._touch(path, action, seeded=index < other.files_seeded)
        for value, entry in other.identifiers.items():
            self._identifier(str(entry[0]), value, int(entry[1]), str(entry[2]) if len(entry) > 2 else "")
        for index, line in enumerate(other.errors):
            self._error(line, seeded=index < other.errors_seeded)
        self.open_items, self.plan_at = _merge_items(self.open_items, self.plan_at, other.open_items, other.plan_at)
        self.earlier_open, self.earlier_plan_at = _merge_items(
            self.earlier_open, self.earlier_plan_at, other.earlier_open, other.earlier_plan_at
        )
        if _holds_plan(self.open_items):
            # This run's plan stands; an earlier run's is not shown beside it.
            self.earlier_open, self.earlier_plan_at = [], 0.0
        self.compacted_messages = max(self.compacted_messages, other.compacted_messages)

    # -- absorbing -----------------------------------------------------------

    def _add_operator(self, quote: OperatorQuote) -> None:
        """Record a quote; the state keeps earlier runs' quotes before this run's.

        The order is the quotes' order in time, whatever order they were
        absorbed in: a pass that takes an earlier run's question after it took
        this run's steer must not make that question the newest word.
        """
        if not quote.text:
            return
        held = next((q for q in self.operator if q.text == quote.text), None)
        if held is not None:
            if quote.seeded and not held.seeded:
                # Said in this run as well: it counts where this run said it.
                return
            # A passage said again counts where it was said last.
            self.operator.remove(held)
        if quote.seeded:
            self.operator.insert(sum(1 for q in self.operator if q.seeded), quote)
        else:
            self.operator.append(quote)
        while True:
            earlier = [q for q in self.operator if q.seeded]
            if len(earlier) <= _MAX_SEEDED_OPERATOR and (
                len(earlier) <= 1 or sum(len(q.text) for q in earlier) <= _MAX_SEEDED_OPERATOR_CHARS
            ):
                break
            del self.operator[0]
            self.seeded_dropped += 1
        while len(self.operator) > _MAX_OPERATOR:
            gone = self.operator.pop(0)
            if gone.seeded:
                self.seeded_dropped += 1
            else:
                self.operator_dropped += 1

    def _touch(self, path: str, action: str, *, seeded: bool = False) -> None:
        if seeded:
            # An earlier run's touch is older than anything this run recorded,
            # and newer than the earlier touches already held.
            if path not in self.files:
                entries = list(self.files.items())
                entries.insert(self.files_seeded, (path, action))
                self.files = dict(entries)
                self.files_seeded += 1
                self._trim_files()
            return
        if path in self.files:
            if list(self.files).index(path) < self.files_seeded:
                self.files_seeded -= 1
            del self.files[path]
        self.files[path] = action
        self._trim_files()

    def _trim_files(self) -> None:
        while len(self.files) > _MAX_FILES:
            self.files.pop(next(iter(self.files)))
            self.files_seeded = max(0, self.files_seeded - 1)

    def _identifier(self, kind: str, value: str, rank: int, context: str = "") -> None:
        previous = self.identifiers.pop(value, None)
        if previous is not None:
            if int(previous[1]) < rank or (int(previous[1]) == rank and not context):
                context = str(previous[2]) if len(previous) > 2 else context
            rank = min(rank, int(previous[1]))
        self.identifiers[value] = [kind, rank, context]
        if len(self.identifiers) > _MAX_IDENTIFIERS:
            # Oldest of the lowest rank present goes first.
            worst = max(int(entry[1]) for entry in self.identifiers.values())
            for key, entry in self.identifiers.items():
                if int(entry[1]) == worst:
                    del self.identifiers[key]
                    break

    def _error(self, line: str, *, seeded: bool = False) -> None:
        if not line:
            return
        if line in self.errors:
            at = self.errors.index(line)
            if seeded or at >= self.errors_seeded:
                return
            # This run saw it too: it counts where this run saw it.
            del self.errors[at]
            self.errors_seeded -= 1
            self.errors.append(line)
            return
        if seeded:
            self.errors.insert(self.errors_seeded, line)
            self.errors_seeded += 1
        else:
            self.errors.append(line)
        excess = max(0, len(self.errors) - _MAX_ERRORS)
        del self.errors[:excess]
        self.errors_seeded = max(0, self.errors_seeded - excess)

    def _identifiers_from(self, text: str, *, rank: int, seeded: bool = False) -> None:
        if seeded:
            rank = max(rank, RANK_EARLIER)
        # A value is kept with the line it stood on: "0.0.0.0:47031" alone does
        # not say it is the admin console's address, and a later turn asked
        # for the admin port has to be able to tell.
        for line in text.splitlines():
            for kind, value in extract_identifiers(line, from_tool_output=False):
                self._identifier(kind, value, rank, _context(line, value))

    def absorb(
        self,
        messages: Iterable[Message],
        *,
        roles: ToolRoleMap = EMPTY_TOOL_ROLE_MAP,
        is_operator: Callable[[Message], bool],
        skip: Callable[[Message], bool],
        tool_names: dict[str, str] | None = None,
        source: str = "",
    ) -> None:
        """Record what ``messages`` carry before they leave the window.

        ``is_operator`` says which user turns the operator wrote, and a host's
        :data:`OPERATOR_WORDS_METADATA_KEY` overrides it (:func:`operator_words`);
        ``skip`` says which messages are compaction artefacts (earlier
        summaries, the ledger itself) and must not be read again — a summary's
        wording is a model's, and taking values from it would launder them into
        the ledger. ``source`` names where the pass kept the originals, which a
        quote cut for room points to.
        """
        names = dict(tool_names or {})
        for message in messages:
            if skip(message):
                continue
            self.compacted_messages += 1
            seeded = is_seeded_message(message)
            self.own_content = self.own_content or not seeded
            for passage in operator_words(message, is_operator=is_operator):
                self._add_operator(OperatorQuote(passage, source, seeded=seeded))
                self._identifiers_from(passage, rank=RANK_OPERATOR, seeded=seeded)
            # The blocks are read whatever the message is: an operator's turn
            # has no tool call or result to read, and a runtime note that
            # relays the operator's words may carry both.
            for block in message.content_blocks:
                if isinstance(block, TextBlock) and message.role is MessageRole.assistant:
                    self._identifiers_from(block.text, rank=RANK_STATED, seeded=seeded)
                elif isinstance(block, ToolUseBlock):
                    names[block.tool_call_id] = block.name
                    self._absorb_call(block, roles, seeded=seeded, at=message.created_at.timestamp())
                elif isinstance(block, ToolResultBlock) and not is_compacted_placeholder(block.content):
                    # A masked output was recorded when it was masked; what is
                    # on the block now is the placeholder, whose digests and
                    # sizes are not values anybody used.
                    self.absorb_result(
                        block, tool_name=names.get(block.tool_call_id, ""), source=source, seeded=seeded
                    )

    def _absorb_call(self, block: ToolUseBlock, roles: ToolRoleMap, *, seeded: bool = False, at: float = 0.0) -> None:
        arguments = _arguments(block)
        held = roles.roles_of(block.name)
        path = _path_argument(arguments, roles)
        if path:
            self._touch(path, _tool_action(block.name, roles), seeded=seeded)
        if ToolRole.records_plan in held:
            rendered = [
                _clip(f"{key}: {value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}", _OPEN_ITEM_MAX_CHARS)
                for key, value in arguments.items()
            ]
            self._record_plan([f"{_PLAN_PREFIX}{block.name}) — {line}" for line in rendered][:_MAX_OPEN], seeded=seeded, at=at)
        elif ToolRole.asks_user in held:
            question = next((v for v in arguments.values() if isinstance(v, str) and v.strip()), "")
            if question:
                self._record_question(_clip(f"asked the operator: {question}", _OPEN_ITEM_MAX_CHARS), seeded=seeded)
        for kind, value in extract_identifiers(block.arguments_json or "", from_tool_output=False):
            if value != path and value not in self.files:
                self._identifier(kind, value, RANK_EARLIER if seeded else RANK_CALL)

    def _record_plan(self, items: list[str], *, seeded: bool, at: float) -> None:
        """Record a plan: the latest one stands, whichever order the passes met them in.

        This run's plan replaces what was held, an earlier run's plan included.
        An earlier run's plan never replaces this run's, and between two of an
        earlier run's the one recorded later (by the time of its message) wins.
        Two plans with the same stamp are ordered by when they were absorbed:
        the one absorbed last stands. Within one pass that is history order; a
        host that re-stamps its seeded turns should give them distinct times.
        """
        if seeded:
            if _holds_plan(self.open_items) or (_holds_plan(self.earlier_open) and at < self.earlier_plan_at):
                return
            self.earlier_open, self.earlier_plan_at = items, at
            return
        if _holds_plan(self.open_items) and at < self.plan_at:
            return
        self.open_items, self.plan_at = items, at
        self.earlier_open, self.earlier_plan_at = [], 0.0

    def _record_question(self, item: str, *, seeded: bool) -> None:
        if seeded:
            if _holds_plan(self.open_items):
                # Asked before this run's plan was made; that plan replaced it.
                return
            self.earlier_open.append(item)
            del self.earlier_open[: max(0, len(self.earlier_open) - _MAX_OPEN)]
            return
        self.open_items.append(item)
        del self.open_items[: max(0, len(self.open_items) - _MAX_OPEN)]

    def absorb_result(
        self, block: ToolResultBlock, *, tool_name: str, source: str = "", seeded: bool = False
    ) -> None:
        """Record one tool output: its failure, and the values on its distinct lines.

        Every shape is read from the lines the output does not repeat
        (:func:`distinct_lines`); from the rest only the shapes that are rarely
        noise — URLs, UUIDs, absolute paths, host:port pairs, version tags. An
        output marked as the operator's reply (:data:`OPERATOR_WORDS_METADATA_KEY`)
        is quoted whole as well: it is the answer to a question the model
        asked, and a later turn needs the operator's wording of it, not a
        handful of values from it. ``seeded`` says the output came from a message
        an earlier run produced: what it yields ranks behind this run's values.
        """
        self.own_content = self.own_content or not seeded
        content = block.canonical_content or block.content
        operator_reply = block.metadata.get(OPERATOR_WORDS_METADATA_KEY) is True
        # A session seed's own mask says how big an output was, not what it
        # held: its wording is no value anybody used, and its sizes and counts
        # would be read as identifiers. What it kept of the output is read. The
        # mask is the seed's, so it is looked for only in a seeded output the
        # seed marked as masked (or, for a seed written before the mark, one
        # that has the mask's shape): this run's own output that begins with
        # the same line is ordinary text, and so is the operator's reply unless
        # the seed marked it.
        mask_flag = block.metadata.get(SESSION_SEED_MASK_METADATA_KEY)
        mask: SeedMask | None = None
        if seeded and mask_flag is not False and (mask_flag is True or not operator_reply):
            mask = parse_seed_mask(content)
        quoted = content
        if mask is not None:
            content = "\n".join(mask.lines)
            # What the seed kept of a long reply is quoted, and the quote says
            # it is the head of something longer: the mask's own wording is not
            # the operator's.
            quoted = "\n".join([*mask.lines, _masked_reply_cut_note(mask.characters)])
        if operator_reply and quoted.strip():
            kept = f"blob {block.canonical_ref}" if block.canonical_ref else source
            self._add_operator(
                OperatorQuote(quoted.strip(), kept, f"reply to {tool_name or 'a question'}", seeded=seeded)
            )
            self._identifiers_from(content, rank=RANK_OPERATOR, seeded=seeded)
        if block.is_error or (mask is not None and mask.reported_error):
            first = _first_line(content)
            if first:
                self._error(f"{tool_name or 'tool'}: {first}", seeded=seeded)
        for kind, value in extract_identifiers(content, from_tool_output=True):
            self._identifier(kind, value, RANK_EARLIER if seeded else RANK_CALL)
        for line in distinct_lines(content, limit=_DISTINCT_LINES_READ):
            for kind, value in extract_identifiers(line, from_tool_output=False):
                self._identifier(kind, value, RANK_EARLIER if seeded else RANK_STATED, _context(line, value))

    # -- rendering -----------------------------------------------------------

    def budget(self, rc: LoopConstants) -> int:
        """Tokens the rendered ledger may spend: a share of the window, clamped."""
        scaled = int(rc.model_context_window * rc.compaction_ledger_ratio)
        return max(rc.compaction_ledger_min_tokens, min(rc.compaction_ledger_max_tokens, scaled))

    def render(self, rc: LoopConstants, *, budget_tokens: int | None = None) -> str:
        """The ledger message body, within its budget, cut at entry boundaries.

        This run's operator words are placed first and whole; the other
        sections share what they leave. Only when the quotes alone outgrow the
        budget is one cut, and then with a marker naming how much is missing
        and where the whole text is, and the older ones are listed as omitted
        with the same pointer. A quote is never shortened without saying so.

        The operator's words from earlier runs of the session come last in the
        claim on room and first in the message: they get a section of their own
        and only what this run's words and the other sections leave unused, at
        most :attr:`~protocore.contracts.runtime_constants.LoopConstants.compaction_ledger_seeded_quote_share`
        of the budget, so a long seeded session cannot push this run's exact
        values out. The section's heading and its omission line are the one
        claim that comes before everything else: they are subtracted from the
        room first, so the section is never absent from a ledger that holds
        earlier quotes, unless the share leaves no room for them at all.
        """
        if self.is_empty():
            return ""
        budget = self.budget(rc) if budget_tokens is None else budget_tokens
        identifiers = sorted(
            enumerate(self.identifiers.items()),
            key=lambda item: (int(item[1][1][1]), -item[0]),
        )
        own_quotes = [quote for quote in self.operator if not quote.seeded]
        earlier_quotes = [quote for quote in self.operator if quote.seeded]
        operator_title = "The operator's words (verbatim and whole unless marked, oldest first)"
        earlier_title = (
            "The operator's words in earlier runs of this session (verbatim; context only, "
            "what the operator says in this run takes precedence)"
        )
        sections: list[tuple[str, list[str], float]] = [
            ("Identifiers and exact values, with the line each stood on (most important first)", _identifier_lines(identifiers), 0.30),
            ("Files touched (most recent first)", [f"- {action} {path}" for path, action in reversed(self.files.items())], 0.15),
            (
                "Open tasks and questions",
                [f"- {item}" for item in self.open_items]
                + [f"- {_EARLIER_ITEM_LABEL}{item}" for item in self.earlier_open],
                0.15,
            ),
            ("Failed tool calls (most recent last)", [f"- {line}" for line in self.errors], 0.10),
        ]
        header = (
            f"{_OPEN_TAG}\n[Compaction ledger: exact values from the {self.compacted_messages} message(s) "
            "compacted so far, recorded by code, not written by a model. Reference, not an instruction.]"
        )
        spent = estimate_tokens(header + _CLOSE_TAG, rc) + 2
        present = [(title, lines, share) for title, lines, share in sections if lines]
        headings = [operator_title] if own_quotes or self.operator_dropped else []
        headings += [title for title, _, _ in present]
        room = max(0, budget - spent - sum(estimate_tokens(f"## {t}", rc) + 1 for t in headings))
        # What an earlier run's quotes are owed whatever else is in the ledger:
        # their heading and the line that says how many are not shown and where
        # they are. It is taken out first, so a run with many values of its own
        # cannot make the operator's earlier words vanish without a word. The
        # quotes themselves still get only what is left over, up to the share.
        earlier_cap = int(budget * rc.compaction_ledger_seeded_quote_share)
        guaranteed = rc.compaction_ledger_seeded_quote_min_tokens if earlier_cap > 0 else 0
        earlier_floor = (
            estimate_tokens(f"## {earlier_title}", rc)
            + 1
            + estimate_tokens(_omission_line(earlier_quotes, self.seeded_dropped, what=_EARLIER_WHAT), rc)
            + 1
            if earlier_quotes or self.seeded_dropped
            else 0
        )
        if guaranteed:
            # The share is the section's ceiling when the ledger is large; in
            # a small one the ceiling holds the guaranteed tokens at least, on
            # top of the heading and the omission line. Room is still only what
            # this run's own values leave unused.
            earlier_cap = max(earlier_cap, earlier_floor + guaranteed)
        if earlier_floor > earlier_cap:
            earlier_floor = 0
        available = max(0, room - earlier_floor)
        operator_lines = _own_quote_lines(own_quotes, self.operator_dropped, rc, available)
        available = max(0, available - sum(estimate_tokens(line, rc) + 1 for line in operator_lines))
        costs = {title: [estimate_tokens(line, rc) + 1 for line in lines] for title, lines, _ in present}
        total_share = sum(share for _, _, share in present) or 1.0
        grants = {title: int(available * share / total_share) for title, _, share in present}
        need = {title: sum(costs[title]) for title, _, _ in present}
        spare = sum(max(0, grants[t] - need[t]) for t in grants)
        for title, _, _ in present:
            if need[title] > grants[title] and spare > 0:
                extra = min(spare, need[title] - grants[title])
                grants[title] += extra
                spare -= extra
        kept: dict[str, list[int]] = {}
        spent_sections = 0
        for title, lines, _share in present:
            cost = costs[title]
            # Failures lose their OLDEST first; the other sections are already
            # ordered most-important first.
            keep_newest = title.startswith("Failed")
            order = range(len(lines) - 1, -1, -1) if keep_newest else range(len(lines))
            chosen: list[int] = []
            used = 0
            for index in order:
                if used + cost[index] > grants[title]:
                    break
                chosen.append(index)
                used += cost[index]
            chosen.sort()
            kept[title] = chosen
            spent_sections += used
        # Earlier runs' quotes take what this run's values left unused, up to
        # their share; the heading is paid out of that room too.
        earlier_room = (
            min(earlier_cap, available + earlier_floor - spent_sections)
            - estimate_tokens(f"## {earlier_title}", rc)
            - 1
        )
        earlier_lines = (
            _earlier_quote_lines(earlier_quotes, self.seeded_dropped, rc, earlier_room)
            if (earlier_quotes or self.seeded_dropped) and earlier_room > 0
            else []
        )
        out = [header]
        if earlier_lines:
            out.append(f"## {earlier_title}")
            out.extend(earlier_lines)
        if operator_lines:
            out.append(f"## {operator_title}")
            out.extend(operator_lines)
        for title, lines, _share in present:
            chosen = kept[title]
            if not chosen:
                continue
            omitted = len(lines) - len(chosen)
            out.append(f"## {title}" + (f" ({omitted} omitted)" if omitted else ""))
            out.extend(lines[index] for index in chosen)
        out.append(_CLOSE_TAG)
        return "\n".join(out)


def _fit_quotes(quotes: Sequence[OperatorQuote], rc: LoopConstants, room: int) -> tuple[list[str], list[OperatorQuote]]:
    """The quotes within ``room`` tokens: newest kept whole first.

    Newest first because the latest word on a matter is the one in force.
    The first quote that does not fit whole is cut with an explicit marker
    when enough room is left to be worth reading; every older one is returned
    as omitted. Returns the lines, oldest first, and the omitted quotes.
    """
    lines: list[str] = []
    used = 0
    full = False
    omitted: list[OperatorQuote] = []
    for position in range(len(quotes) - 1, -1, -1):
        quote = quotes[position]
        if full:
            # Once one quote has not fitted whole, no older one is shown:
            # a gap in the middle of the operator's words would read as if
            # nothing had been said in between.
            omitted.append(quote)
            continue
        whole = _quote_line(quote, quote.text)
        cost = estimate_tokens(whole, rc) + 1
        if used + cost <= room:
            lines.append(whole)
            used += cost
            continue
        full = True
        # The marker is priced at its longest, so the head cut to the room
        # that is left cannot push the line past it.
        marker_cost = estimate_tokens(_quote_line(quote, "") + "\n" + _cut_marker(quote, len(quote.text)), rc) + 1
        head = _cut_to_tokens(quote.text, room - used - marker_cost, rc) if room - used - marker_cost >= _OPERATOR_CUT_MIN_TOKENS else ""
        if head:
            lines.append(_quote_line(quote, f"{head}\n{_cut_marker(quote, len(quote.text) - len(head))}"))
        else:
            omitted.append(quote)
    lines.reverse()
    return lines, omitted


def _omission_line(omitted: Sequence[OperatorQuote], dropped: int, *, what: str) -> str:
    """One line saying how many quotes are not shown and where their whole text is."""
    sources = sorted({quote.source or _TRANSCRIPT_SOURCE for quote in omitted} | ({_TRANSCRIPT_SOURCE} if dropped else set()))
    return f"- [{len(omitted) + dropped} {what} omitted for room — full text in {', '.join(sources)}]"


def _own_quote_lines(quotes: Sequence[OperatorQuote], dropped: int, rc: LoopConstants, room: int) -> list[str]:
    """This run's quotes within ``room`` tokens, with a line for the ones not shown.

    Every older quote, and every one the state no longer holds, is named in one
    omission line with where the whole text lives.
    """
    lines, omitted = _fit_quotes(quotes, rc, room)
    if omitted or dropped:
        lines.insert(0, _omission_line(omitted, dropped, what="earlier message(s) of the operator's words"))
    return lines


_EARLIER_WHAT: Final[str] = "message(s) of the operator's words from earlier runs"


def _earlier_quote_lines(quotes: Sequence[OperatorQuote], dropped: int, rc: LoopConstants, room: int) -> list[str]:
    """Earlier runs' quotes, and the line for those not shown, all within ``room`` tokens.

    Unlike this run's quotes the omission line is paid for out of the room, so
    the section never outgrows the share it was given.
    """
    lines, omitted = _fit_quotes(quotes, rc, room)
    if not (omitted or dropped):
        return lines
    reserve = estimate_tokens(_omission_line(quotes, dropped, what=_EARLIER_WHAT), rc) + 1
    if room < reserve:
        return []
    lines, omitted = _fit_quotes(quotes, rc, room - reserve)
    lines.insert(0, _omission_line(omitted, dropped, what=_EARLIER_WHAT))
    return lines


def _quote_line(quote: OperatorQuote, text: str) -> str:
    return f"- ({quote.label}) {text}" if quote.label else f"- {text}"


def _cut_marker(quote: OperatorQuote, missing: int) -> str:
    return (
        f"[… {missing} more characters of the operator's words — "
        f"full text in {quote.source or _TRANSCRIPT_SOURCE}]"
    )


def _identifier_lines(ordered: Sequence[tuple[int, tuple[str, list[Any]]]]) -> list[str]:
    """One entry per source line, in priority order: several values on one line share it."""
    lines: list[str] = []
    seen: set[str] = set()
    for _index, (value, entry) in ordered:
        context = str(entry[2]) if len(entry) > 2 and entry[2] else ""
        text = context if value in context else value
        if text in seen:
            continue
        seen.add(text)
        lines.append(f"- {text}")
    return lines


def is_seeded_message(message: Message) -> bool:
    """Whether a session seed carried this message in from an earlier run."""
    return message.metadata.get(SESSION_HISTORY_SEED_METADATA_KEY) is True


def is_ledger(message: Message) -> bool:
    return message.metadata.get(LEDGER_METADATA_KEY) is not None


def ledger_from_history(history: Sequence[Message]) -> Ledger:
    """The ledger state the history carries: every ledger message merged, oldest first."""
    merged = Ledger()
    for message in history:
        if is_ledger(message):
            held = Ledger.from_dict(message.metadata.get(LEDGER_METADATA_KEY))
            if is_seeded_message(message):
                # Carried in by a session seed: what it holds was recorded by
                # an earlier run, whatever it was when that run wrote it.
                held.as_earlier_run()
            merged.merge(held)
    return merged


def ledger_message(ledger: Ledger, rc: LoopConstants) -> Message | None:
    """The ledger as a user-role message carrying its own state, or ``None`` when empty.

    A ledger read only from messages a session seed carried in is tagged as
    seeded too, so the run leaves it out of what it persists, as it does the
    messages the ledger was built from.
    """
    body = ledger.render(rc)
    if not body:
        return None
    metadata: dict[str, Any] = {LEDGER_METADATA_KEY: ledger.to_dict()}
    if not ledger.own_content:
        metadata[SESSION_HISTORY_SEED_METADATA_KEY] = True
    return Message(role=MessageRole.user, content_blocks=[TextBlock(text=body)], metadata=metadata)


__all__ = [
    "LEDGER_METADATA_KEY",
    "RANK_CALL",
    "RANK_EARLIER",
    "RANK_OPERATOR",
    "RANK_STATED",
    "Ledger",
    "OperatorQuote",
    "distinct_lines",
    "extract_identifiers",
    "is_ledger",
    "is_seeded_message",
    "ledger_from_history",
    "ledger_message",
    "operator_words",
]
