"""Compaction wire-format placeholders — byte-deterministic renderer.

``PROTOCOL_COMPACTED_TOOL_RESULT_V1:SNAPSHOT`` / ``:RERUN`` placeholders
preserve exact provenance after compaction.

The placeholder optionally carries the originating tool NAME plus a short
head/tail PREVIEW of the original content, base64-encoded so they can hold
arbitrary bytes (pipes, newlines, Cyrillic) without colliding with the
pipe-delimited frame.  This makes a compacted tool result *recoverable* —
the model can see what was shed and re-fetch it through the normal
file/Bash tools — instead of the prior information dead-end.  (A full
``recall_artifact`` recall tool is deferred; the blob is already stored,
only the read tool is missing.)  Older placeholders with no trailing
tool/preview fields still parse — the extra fields are optional and
default to empty.

Pure renderer = byte-deterministic across pods.
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Final, Literal

from protocore.constants import PROTOCOL_COMPACTED_TOOL_RESULT_V1
from protocore.contracts.types import CompactionSourceRef

CompactionVariant = Literal["SNAPSHOT", "RERUN"]

_MARKER: Final[str] = PROTOCOL_COMPACTED_TOOL_RESULT_V1


def _b64(text: str) -> str:
    """URL-safe base64 of ``text`` (no ``|`` or newline in the alphabet)."""
    if not text:
        return ""
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def _unb64(token: str) -> str:
    """Inverse of :func:`_b64`. Empty token → empty string."""
    if not token:
        return ""
    return base64.urlsafe_b64decode(token.encode("ascii")).decode("utf-8")


def render_compacted_placeholder(
    ref: CompactionSourceRef,
    variant: CompactionVariant = "SNAPSHOT",
) -> str:
    """Render a wire-format placeholder string.

    Format::

        PROTOCOL_COMPACTED_TOOL_RESULT_V1:SNAPSHOT|{blob_ref}|{sha256}|{tokens}|{label}|{tool_name_b64}|{preview_b64}

    Byte-deterministic — same inputs always yield same output. Used as
    the message-content replacement for compacted tool results. The two
    trailing base64 fields hold the originating tool name
    and a short content preview; both default to empty so a ref with no
    enrichment renders the original 5-field frame plus two empty tails.
    """
    return (
        f"{_MARKER}:{variant}|"
        f"{ref.blob_ref}|{ref.sha256}|{ref.original_tokens}|{ref.label}|"
        f"{_b64(ref.tool_name)}|{_b64(ref.preview)}"
    )


# ``label`` is always a pipe-free token (e.g. ``tool_result``) so it is
# matched non-greedily as ``[^|]*``; the two optional trailing base64
# fields (tool_name, preview) are appended after it. Both are optional so
# a legacy 5-field placeholder (no trailing pipes) still parses.
_PARSE_RE = re.compile(
    rf"^{re.escape(_MARKER)}:(?P<variant>SNAPSHOT|RERUN)\|"
    r"(?P<blob_ref>[^|]+)\|"
    r"(?P<sha256>[a-fA-F0-9]*)\|"
    r"(?P<tokens>\d+)\|"
    r"(?P<label>[^|]*)"
    r"(?:\|(?P<tool_name>[^|]*)\|(?P<preview>[^|]*))?$"
)


def parse_compacted_placeholder(text: str) -> tuple[CompactionSourceRef, CompactionVariant] | None:
    """Parse a placeholder string back to a ref + variant.

    Returns ``None`` if ``text`` is not a placeholder. Inverse of
    :func:`render_compacted_placeholder`. Tolerates legacy 5-field
    placeholders (no trailing tool_name/preview fields), and an empty digest —
    which is what a placeholder says when it points at bytes whose hash the
    writer had no honest way to state. Only the first line is the frame:
    compaction follows it with a line written for the model to read.
    """
    match = _PARSE_RE.match(text.strip().split("\n", 1)[0])
    if not match:
        return None
    tool_name_token = match.group("tool_name") or ""
    preview_token = match.group("preview") or ""
    return (
        CompactionSourceRef(
            blob_ref=match["blob_ref"],
            sha256=match["sha256"],
            original_tokens=int(match["tokens"]),
            label=match["label"],
            tool_name=_unb64(tool_name_token),
            preview=_unb64(preview_token),
        ),
        match["variant"],  # type: ignore[return-value]
    )


def is_compacted_placeholder(text: str) -> bool:
    """Return ``True`` if ``text`` begins with the wire-format marker."""
    return text.strip().startswith(f"{_MARKER}:")


SEED_MASK_KEPT_HEADING: Final[str] = "Lines kept from it:"
"""Heading above the lines of a masked output that were kept verbatim."""

_SEED_MASK_HEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"\[Output of [^\n]+? from an earlier turn, (?P<characters>\d+) characters, "
    r"not in this context(?P<error>; it reported an error)?\.\]"
)
_SEED_MASK_MORE_RE: Final[re.Pattern[str]] = re.compile(r"\(\+\d+ more such lines not kept\)")
_SEED_MASK_PREVIEW_RE: Final[re.Pattern[str]] = re.compile(r"It began with \d+ characters:")


def render_seed_mask_head(tool_name: str, characters: int, *, error: bool) -> str:
    """The first line of a tool output a session seed carried masked.

    The one place the line is written; :func:`parse_seed_mask` reads it
    back, so the two cannot drift apart.
    """
    reported = "; it reported an error" if error else ""
    return f"[Output of {tool_name} from an earlier turn, {characters} characters, not in this context{reported}.]"


def render_seed_mask_more(count: int) -> str:
    """The line that says how many kept lines did not fit the mask."""
    return f"(+{count} more such lines not kept)"


def render_seed_mask_preview_heading(characters: int) -> str:
    """The line above the head of the output a mask carries."""
    return f"It began with {characters} characters:"


@dataclass(frozen=True, slots=True)
class SeedMask:
    """What a seed's mask of a tool output carries besides its own wording."""

    lines: tuple[str, ...]
    """The lines of the original output the mask kept, and the head it began with."""
    reported_error: bool
    """Whether the mask says the output was an error."""
    characters: int
    """How long the whole output was."""


def parse_seed_mask(text: str) -> SeedMask | None:
    """The content of a seed mask in ``text``, or ``None`` when ``text`` is no mask.

    A mask's own wording (its first line, the headings, the count of lines not
    kept) says how big the output was, not what it held; the lines left are the
    ones the mask kept from the output itself and the head it began with. This
    reads shape only: whether the text is a mask the seed wrote is for the
    caller to know (:data:`~protocore.contracts.types.SESSION_SEED_MASK_METADATA_KEY`).
    """
    lines = text.lstrip().splitlines()
    if not lines:
        return None
    head = _SEED_MASK_HEAD_RE.fullmatch(lines[0].rstrip())
    if head is None:
        return None
    return SeedMask(
        lines=tuple(
            line
            for line in lines[1:]
            if line.strip() != SEED_MASK_KEPT_HEADING
            and _SEED_MASK_MORE_RE.fullmatch(line.strip()) is None
            and _SEED_MASK_PREVIEW_RE.fullmatch(line.strip()) is None
        ),
        reported_error=head["error"] is not None,
        characters=int(head["characters"]),
    )


__all__ = [
    "SEED_MASK_KEPT_HEADING",
    "CompactionVariant",
    "SeedMask",
    "is_compacted_placeholder",
    "parse_compacted_placeholder",
    "parse_seed_mask",
    "render_compacted_placeholder",
    "render_seed_mask_head",
    "render_seed_mask_more",
    "render_seed_mask_preview_heading",
]
