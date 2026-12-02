# ruff: noqa: RUF001 — Bilingual RU+EN default prompt strings intentionally use Cyrillic characters.
"""LoopConstants — frozen Pydantic snapshot + Provider Protocol.

The only configuration surface that flows core ↔ the host. Snapshot is
**always passed by value** into per-turn ``query()`` — no global state, no
module-level cache.

Canonical inputs only — derived values (e.g. compaction trigger tokens)
are computed via :mod:`protocore.runtime.context.budgets`. No prompt
strings live here (anti-pattern from v1 — moved to ``prompts/templates/``).
"""
from __future__ import annotations

from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from protocore.constants import MAX_DATA_NESTING_DEPTH

LONG_RUN_LOOP_GUARD: dict[str, object] = {
    "loop_guard_enabled": True,
    "loop_guard_identical_tool_limit": 30,
    "loop_guard_nudge_max": 3,
    "max_consecutive_tool_errors": 8,
}
"""What :meth:`LoopConstants.long_run` sets over the defaults.

The defaults — three identical calls, one nudge, three failures of one tool —
were tuned for short runs. A run of a couple of hundred turns legitimately
re-runs the same test command and re-reads the same file many times, and three
failures of one tool across hundreds of turns is not a broken tool. These are
the values a long-running deployment settled on; the defaults stay as they are
for everyone else.
"""


class LoopConstants(BaseModel):
    """Frozen snapshot of every runtime-tunable threshold.

    Updates from dashboard land in PG ``runtime_constants`` table;
    the host :class:`RuntimeConstantsProvider` reads + caches, watches
    Redis pub/sub for invalidation, and rebuilds a fresh frozen snapshot
    on each invalidation. Snapshot is then injected per-turn.

    ALL fields are canonical inputs — formula-derived values (token budgets +
    the compaction trigger) are computed by
    :func:`protocore.runtime.context.budgets.derive_budgets`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

 # ----- Model context window -----
    model_context_window: int = Field(
        default=49_152,
        gt=0,
        description=(
            "Per-scope context window (tokens). Synced at run setup from the "
            "resolved provider's llm_provider_config.context_window so budgets "
            "track the model actually serving the run; an explicit per-tenant "
            "override takes precedence over the provider window. This default is "
            "the fallback when neither is available."
        ),
    )

 # ----- Compaction thresholds (canonical fractions) -----
    compaction_trigger_ratio: float = Field(
        default=0.8,
        gt=0.0,
        le=1.0,
        description="Fraction of context window above which compaction is triggered.",
    )
    provider_reserves_output_in_context_window: bool = Field(
        default=True,
        description=(
            "Whether the serving stack counts the requested output budget "
            "against the same context window as the prompt. Self-hosted "
            "inference servers commonly do: they refuse any request whose "
            "prompt plus max output exceeds the window, so the largest prompt "
            "that is accepted is the window less the output reserve, and the "
            "compaction trigger has to sit below THAT rather than below the "
            "window. Hosted APIs commonly size the input window independently "
            "of the requested output, and there the deduction only gives away "
            "usable window. True by default because the deduction is safe "
            "everywhere — it compacts earlier than strictly necessary — while "
            "its absence is a run that cannot recover on a server that does "
            "reserve. Set False on a provider that does not, to get the whole "
            "window back."
        ),
    )
    compaction_trigger_turn_headroom_ratio: float = Field(
        default=0.10,
        ge=0.0,
        lt=1.0,
        description=(
            "Fraction of the context window kept free above the compaction "
            "trigger so that ONE more turn fits before the request stops being "
            "accepted. A server that reserves the output budget inside the "
            "window rejects any prompt above window - max output, so the "
            "trigger has to sit below that cliff rather than merely below the "
            "window; and it has to sit a whole turn below it, because the "
            "check runs BEFORE a turn whose tool results can add tens of "
            "thousands of tokens and because the character-based estimate runs "
            "short of the provider's own count. A tenth of the window: a fresh "
            "tool result is cut to tool_result_truncation_ratio of the window "
            "where it enters, so one turn's result fits it, and a larger batch "
            "is what reactive recovery is for."
        ),
    )
    compaction_target_ratio: float = Field(
        default=0.6,
        gt=0.0,
        lt=1.0,
        description=(
            "Where a compaction pass aims, as a fraction of the room it can "
            "work in: the pass keeps compacting until the whole prompt is at or "
            "below F + (trigger - F) x this ratio, where F is what no tier can "
            "remove (system prompt, tools and the protected history). The gap "
            "between the target and the trigger is "
            "the hysteresis that keeps the gate from firing again on the next "
            "iteration: one pass buys room for many turns rather than one."
        ),
    )
    compaction_emergency_ratio: float = Field(
        default=0.95,
        gt=0.0,
        le=1.0,
        description="Cliff: above this fraction, emergency clear runs unconditionally.",
    )
    compaction_min_gain_ratio: float = Field(
        default=0.03,
        ge=0.0,
        le=0.5,
        description=(
            "A routine compaction that frees less than this fraction of the prompt "
            "achieved nothing the next iteration will not undo; the per-iteration "
            "gate then stands down for compaction_no_gain_backoff_iterations "
            "iterations instead of paying for the same empty pass every time. "
            "The emergency cliff is not subject to the backoff."
        ),
    )
    compaction_no_gain_backoff_iterations: int = Field(
        default=6,
        ge=0,
        description=(
            "Iterations the per-iteration compaction gate skips after a pass that "
            "freed less than compaction_min_gain_ratio. 0 disables the backoff."
        ),
    )
    compaction_no_gain_backoff_growth_ratio: float = Field(
        default=0.1,
        gt=0.0,
        description=(
            "The no-gain backoff ends early once the prompt has grown by this "
            "fraction of its size when the backoff was set: the new content may "
            "be exactly what the pass can shed. A context refusal ends it too."
        ),
    )
    compaction_proactive_suspension_iterations: int = Field(
        default=6,
        ge=1,
        description=(
            "After a proactive compaction pass exhausts compaction_failed_max_retries, "
            "the proactive gates skip their summariser tiers for this many gate "
            "visits; the no-LLM truncation tier keeps running. A provider or local "
            "context refusal lifts the suspension at once."
        ),
    )
    compaction_proactive_suspension_growth_ratio: float = Field(
        default=0.1,
        gt=0.0,
        description=(
            "A suspension of proactive compaction also ends once the prompt has "
            "grown by this fraction of its size when the suspension began: the "
            "history the summariser failed on is no longer the one in front of it."
        ),
    )
    token_estimate_calibration: float = Field(
        default=1.0,
        ge=1.0,
        le=4.0,
        description=(
            "Multiplier applied to every character-based token estimate. The "
            "heuristic runs short of a real tokenizer on JSON-heavy and non-Latin "
            "text, by a factor that depends on the content; when a provider reports "
            "the true size of a prompt, the loop sets this so that the tiers size "
            "units, budgets and gains in the provider's tokens rather than in an "
            "undercount that leaves them nothing to shrink. 1.0 = uncalibrated. "
            "What a run learns is kept in its snapshot and restored on resume for "
            "the same model, but a new run starts from this value: a host that "
            "knows its model and content runs above the heuristic sets it per "
            "scope, and every new run starts from that instead of from 1.0."
        ),
    )
    token_estimate_calibration_enabled: bool = Field(
        default=True,
        description=(
            "Whether the loop updates token_estimate_calibration from the prompt "
            "sizes providers report. Off, the estimate stays at its configured factor."
        ),
    )
    exact_token_count_enabled: bool = Field(
        default=True,
        description=(
            "Whether the loop asks a provider that can count a rendered request "
            "for that count when the estimate is close to a limit. Only providers "
            "that implement the counting capability are asked; for every other "
            "provider this setting changes nothing."
        ),
    )
    exact_token_count_margin_ratio: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description=(
            "How close to a limit the estimate has to be before the provider is "
            "asked for an exact count, as a share of that limit: the count is "
            "requested once the estimate reaches limit * (1 - ratio). The limits "
            "are the prompt size at which the output cap starts being clipped and "
            "the compaction trigger. A prompt the estimate undercounts by a factor "
            "f is only caught when ratio >= 1 - 1/f. Measured against a vLLM "
            "tokenizer (Qwen 3.6), the heuristic undercounts JSON by 1.76x and "
            "hexadecimal text by 3.53x, which needs 0.72; 0.75 is 1 - 1/4, the "
            "largest undercount token_estimate_calibration can express. 0 asks "
            "only once the estimate itself is over the limit."
        ),
    )
    exact_token_count_timeout_seconds: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "How long the loop waits for a provider's exact count before it "
            "sizes the request by its estimate instead. The count is asked before "
            "the stream opens, outside the stream's idle watchdog, so an endpoint "
            "that does not answer would otherwise hold the turn. It is the "
            "ceiling for any timeout the provider applies to its own count: a "
            "provider bound set higher than this never gets to fire."
        ),
    )
    exact_token_count_failure_backoff_seconds: float = Field(
        default=300.0,
        ge=0.0,
        description=(
            "How long a run stops asking for exact counts after one failed or "
            "timed out. A counting route that hangs would otherwise cost "
            "exact_token_count_timeout_seconds on every iteration near the "
            "edge; while backing off, requests are sized by the estimate. "
            "0 retries on the next request."
        ),
    )
    exact_token_count_cache_max_entries: int = Field(
        default=32,
        gt=0,
        description=(
            "Exact counts a run keeps, keyed by the content of the request they "
            "measured, so a request re-sized on a retry is not counted twice."
        ),
    )
    compaction_per_iteration_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), the inner tool-iteration loop checks the "
            "compaction trigger BEFORE rebuilding the wire payload for the next "
            "assistant stream, so a long single run with many tool iterations "
            "stays context-bounded instead of inflating monotonically until a "
            "provider 413. The routine trigger (compaction_trigger_ratio) drives "
            "a normal compaction; crossing compaction_emergency_ratio drives a "
            "proactive force_compaction. Set false to revert to the "
            "turn-start-only gate (kill-switch). NOTE: this flag gates ONLY the "
            "per-iteration gate. The turn-start emergency cliff is controlled "
            "SEPARATELY by compaction_emergency_proactive_enabled and is NOT "
            "affected by this flag — a full rollback (no proactive compaction at "
            "all) requires setting BOTH compaction_per_iteration_enabled=false "
            "AND compaction_emergency_proactive_enabled=false."
        ),
    )
    compaction_emergency_proactive_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), the compaction_emergency_ratio is active as "
            "a proactive cliff — when estimated history tokens exceed "
            "model_context_window * compaction_emergency_ratio the runtime runs "
            "force_compaction (both tiers unconditionally) BEFORE streaming, "
            "rather than waiting for the provider to raise a "
            "context-window-exceeded error. Gates the per-iteration emergency "
            "branch and the turn-start emergency branch. Set false to disable "
            "the proactive cliff (reactive-413 recovery still applies)."
        ),
    )

 # ----- Tool result truncation -----
    tool_result_truncation_ratio: float = Field(
        default=0.10,
        gt=0.0,
        le=0.5,
        description=(
            "Tool-result size cap as fraction of context window. Default "
            "0.10 (raised from 0.05, which was too aggressive "
            "for small-window models and truncated multi-thousand-line tool "
            "outputs to a sliver). The "
            "0.5 upper bound is a sanity cap — above 50% a single result "
            "would crowd out history."
        ),
    )
    tool_result_entry_cap_tail_share: float = Field(
        default=0.0,
        ge=0.0,
        le=0.9,
        description=(
            "Share of what a fresh result keeps, once it is cut to the "
            "per-result limit where it enters the run, that comes from the end "
            "of the output rather than its head. The omitted middle is marked "
            "between the two. The line that says why a build or a test run "
            "failed is usually the last one, and a head-only cut drops exactly "
            "that. 0 keeps the head alone; 0.25 keeps three quarters head and "
            "one quarter tail."
        ),
    )

 # ----- System prompt / skill index budgets -----
    system_prompt_max_ratio: float = Field(
        default=0.10,
        gt=0.0,
        le=1.0,
        description="System prompt token budget as fraction of context window.",
    )
    skill_index_budget_ratio: float = Field(
        default=0.01,
        gt=0.0,
        le=1.0,
        description="Skill index token budget as fraction of context window.",
    )

 # ----- Run-level tool preconditions -----
 #
 # Bounds for the ordered "call these tools before you may answer" list a run
 # may carry (``QueryEngineConfig.tool_preconditions``, enforced by
 # ``protocore.runtime.run_tool_preconditions``). A run with none is untouched
 # by every one of these.
 #
 # The ``run_`` prefix is load-bearing in an operator's flat constants list:
 # ``tool_preconditions_enabled`` below is the UNRELATED per-tool dependency
 # DAG ("FinalizeFile may not run before AppendFile"), and
 # ``tool_action_preconditions_*`` is a third, also unrelated, gate.
    run_tool_precondition_max_entries: int = Field(
        default=8,
        ge=1,
        le=32,
        description=(
            "Maximum number of entries in a run's ordered tool-precondition "
            "list. Each entry is satisfied by its own sequence of forced "
            "turns, so the list length multiplies the worst-case number of "
            "provider calls a run spends before the agent is free to answer."
        ),
    )
    run_tool_precondition_max_calls: int = Field(
        default=10,
        ge=1,
        le=100,
        description=(
            "Maximum ``calls`` on a single tool-precondition entry — how many "
            "SUCCESSFUL calls of one tool a caller may demand before the "
            "agent is free to answer. The caller-facing layer rejects an "
            "out-of-range value at run creation; the engine config refuses it "
            "as a last line of defence."
        ),
    )
    run_tool_precondition_max_attempts: int = Field(
        default=3,
        ge=1,
        le=20,
        description=(
            "Consecutive unproductive forced turns tolerated per "
            "tool-precondition entry. A turn is unproductive when the forced "
            "tool errored, was not called at all, or could not be forced "
            "because it was missing from that turn's advertised surface; a "
            "SUCCESSFUL call resets the counter. On exhaustion the run fails "
            "naming the tool and its last error — a precondition the caller "
            "asked for is never quietly skipped, and a tool that can never "
            "succeed can never loop the run."
        ),
    )
    run_tool_precondition_error_max_chars: int = Field(
        default=500,
        ge=1,
        le=4000,
        description=(
            "How much of the failing tool's error text is retained to name "
            "the last error in the run's tool-precondition failure reason. "
            "A tool result can be arbitrarily large; the failure reason "
            "travels on an SSE error frame and into the run row."
        ),
    )

 # ----- Read-back of declared files. A tool whose real output is FILES names
 # the paths in its result metadata; while one of them is unread the loop
 # forces the workspace read tool, so the caller cannot answer from the pointer
 # alone. Engages on the tool's own declaration, releases itself the moment the
 # last path is read, and is inert for a caller that reads what it was given.
    pending_reads_enabled: bool = Field(
        default=False,
        description=(
            "Master kill-switch for the declared-file read-back gate. When "
            "True, a tool result that declares paths the caller must open puts "
            "the workspace read tool in the provider's native tool_choice "
            "until every declared path has been read, so a caller cannot "
            "produce a final answer out of a one-line pointer to a file it "
            "never opened. When False the declarations are ignored entirely "
            "and behaviour is BIT-IDENTICAL to a build without the driver. "
            "Inert either way for a run in which no tool declares anything, "
            "and for a caller that reads its files unprompted. "
            "Tenant-overridable.\n\n"
            "Defaults to False because measurement said so. Forcing the whole "
            "file back into the caller's window undoes the saving that handing "
            "it a pointer was for: measured against the same scenarios, peak "
            "caller context rose from ~32k to ~41k, context compaction "
            "returned where there had been none, turn counts roughly doubled, "
            "and answer quality fell rather than rose. The mechanism works "
            "exactly as designed — its logs show the pending set draining — "
            "so what is wrong is the requirement behind it: a gate proving a "
            "caller used something should demand the smallest sufficient "
            "evidence, not the artifact. An installation that hands over small "
            "declarations, or whose callers cannot be trusted to read at all, "
            "may still want it; it is off by default because the shape it was "
            "built for is not the shape it helps."
        ),
    )
    pending_reads_max_forced_attempts: int = Field(
        default=3,
        ge=1,
        le=20,
        description=(
            "Consecutive forced read turns tolerated while the pending set "
            "clears nothing. A turn is unproductive when the forced read "
            "errored, opened a file nobody asked for, or was not called at "
            "all; any read that clears a pending path resets the counter, so "
            "a caller working through five declared files is never starved by "
            "its own progress. On exhaustion the gate RELEASES — the paths are "
            "abandoned, never forced again, and the agent has its whole tool "
            "surface back — because a file that cannot be read must cost a "
            "bounded number of turns and then nothing at all. A turn where the "
            "read tool was missing from the advertised surface is not charged: "
            "the model was never offered the tool."
        ),
    )
    pending_reads_max_paths: int = Field(
        default=32,
        ge=1,
        le=200,
        description=(
            "Largest number of unread declared paths tracked at once. The set "
            "accumulates across tools — a fan-out of three delegations owes "
            "three sets of reads — and rides on every run snapshot, so a tool "
            "returning a pathological list must not be able to grow it "
            "without limit. Declarations past the cap are dropped with a "
            "warning rather than silently, and the ones already pending are "
            "still enforced."
        ),
    )

 # ----- Token counting -----
    token_count_chars_per_token_latin: float = Field(
        default=4.0,
        gt=0.0,
        description="Latin-prose chars-per-token heuristic.",
    )
    token_count_chars_per_token_cyrillic: float = Field(
        default=2.5,
        gt=0.0,
        description="Cyrillic-prose chars-per-token heuristic.",
    )
    token_count_chars_per_token_cyrillic_json_escape: float = Field(
        default=1.2,
        gt=0.0,
        description="Cyrillic-in-JSON-escape chars-per-token (UTF-8 escaped — doubles).",
    )
    token_count_chars_per_token_cjk: float = Field(
        default=1.5,
        gt=0.0,
        description="CJK chars-per-token heuristic.",
    )
    token_count_chars_per_token_json_struct: float = Field(
        default=3.5,
        gt=0.0,
        description="JSON structural chars-per-token (braces, commas, …).",
    )
    token_count_image_tokens: int = Field(
        default=2_000,
        gt=0,
        description=(
            "Flat per-image token estimate for an image content block in the "
            "pre-flight history estimator. Image blocks carry only a blob ref "
            "(no text/content), so the cheap estimator cannot derive a size; a "
            "conservative fixed value (provider vision blocks are capped at a "
            "few thousand tokens) avoids under-counting and triggering "
            "compaction too late."
        ),
    )

 # ----- Tool retrieval / surface -----
    tool_retrieval_top_k: int = Field(
        default=0,
        ge=0,
        description=(
            "Per-message clip of the advertised tool surface: how many tools "
            "retrieval picks for the latest user message, beyond the pinned, "
            "forced and always-load ones, which never count against it. 0 "
            "turns the clip off, and off is the recommended setting: the clip "
            "re-ranks the surface on every user message, so the tool list and "
            "the provider's prompt cache change with it, and a message in one "
            "language finds too little among descriptions written in another. "
            "Keep a large catalogue off the surface with tool_deferral_mode "
            "and ToolSearch instead."
        ),
    )
    tool_deferral_mode: Literal["off", "auto"] = Field(
        default="auto",
        description=(
            "Whether declared tool groups may be held back from the advertised "
            "surface and named in the system prompt instead, to be loaded "
            "with ToolSearch. 'auto' holds back every dynamic group, then "
            "other groups, largest first, while the surface is over "
            "tool_definitions_ratio of the context window or over "
            "max_advertised_tools; it does nothing when no group is declared, "
            "when nothing is over, or when no ToolSearch-like tool (role "
            "discovers_tools) is registered. 'off' always advertises the "
            "whole surface."
        ),
    )
    max_advertised_tools: int = Field(
        default=0,
        ge=0,
        description=(
            "The most tool definitions the provider accepts in one request, "
            "or 0 for no limit. Some providers refuse a request above a fixed "
            "count (128 and 350 are both seen in practice); over it, "
            "tool_deferral_mode 'auto' holds back groups until the surface "
            "plus pinned_tool_max_count loaded tools fits."
        ),
    )
    tool_search_max_results: int = Field(
        default=8,
        gt=0,
        description="Most tools one ToolSearch call lists, best match first.",
    )
    tool_search_autoload_count: int = Field(
        default=3,
        ge=0,
        description=(
            "How many of a ToolSearch query's best matches are loaded at once, "
            "without a separate select: call. A model that searched finds the "
            "tool it needs among the first three nearly every time."
        ),
    )
    tool_catalogue_max_listed_names: int = Field(
        default=12,
        gt=0,
        description=(
            "Above this many held-back tools, a group that declares a name "
            "prefix is listed in the system prompt's tool catalogue by that "
            "prefix and a count instead of by every name."
        ),
    )
    max_tool_calls_per_turn: int = Field(
        default=24,
        ge=0,
        description=(
            "Most tool calls dispatched from one model message, counted over "
            "every stream of it (a recovery that re-asks for the message, "
            "including the re-ask of a call cut under an ordinary finish, "
            "spends what is left, not a new limit); 0 for no limit. Calls "
            "past it are answered with an error each, so every "
            "call still has its result, and none of them runs. A model can "
            "emit a runaway batch of identical calls — over a thousand in one "
            "message has been seen — and each would otherwise run. 24 leaves "
            "room for a genuine fan-out (reading a couple of dozen files at "
            "once) while one runaway message stays well short of the per-run "
            "tool-call soft caps. The refusal the model reads is "
            "``tool_call_per_message_refusal_text``."
        ),
    )
    tool_call_per_message_refusal_text: str = Field(
        default="Not run: per-message tool call limit ({limit}) reached.",
        description=(
            "What a call past ``max_tool_calls_per_turn`` in one model message "
            "is answered with. One short line, because a runaway message "
            "carries one per refused call. The call never ran, and it is not "
            "charged to the circuit breaker or the error streaks. ``{limit}`` "
            "is the per-message limit, ``{tool}`` the refused tool. Empty "
            "string restores the default. Per-tenant overridable."
        ),
    )
    tool_call_budget_refusal_text: str = Field(
        default="Not run: tool-call budget for this run is spent.",
        description=(
            "What a call past the run's tool-call budget "
            "(``leader_tool_call_soft_cap`` / ``subagent_tool_call_soft_cap``) "
            "is answered with, when the budget left in the run is smaller than "
            "the message's batch. One short line, because a runaway message "
            "carries one per refused call. The call never ran, and it is not "
            "charged to the circuit breaker or the error streaks. ``{limit}`` "
            "is the budget, ``{tool}`` the refused tool. Empty string "
            "restores the default. Per-tenant overridable."
        ),
    )
    tool_call_fan_out_cut_text: str = Field(
        default=(
            "Not run: {tool} was cut off by the output limit after {count} "
            "complete tool calls in this message. Make fewer calls per "
            "message."
        ),
        description=(
            "What the call that the output limit cut is answered with, when the "
            "message held nothing but a fan-out of tool calls (no prose, no "
            "write that could be resumed in chunks). Such a message is not "
            "resumed: it closes as an ordinary message, so the tool-call "
            "budget and the wind-down are read before the next one opens. "
            "Emitted once per cut call. ``{count}`` is the number of complete "
            "calls the message made, ``{tool}`` the cut call's tool. Empty "
            "string restores the default. Per-tenant overridable."
        ),
    )
    tool_call_cut_alone_text: str = Field(
        default=(
            "Not run: {tool} was cut off by the output limit, and this run no "
            "longer accepts calls to it. Answer with what you have."
        ),
        description=(
            "What the call that the output limit cut is answered with when the "
            "wind-down in force has withdrawn every tool its message names, "
            "whether or not the message held other calls: there is nothing to "
            "make fewer of, and a resume would ask for calls that are refused "
            "again, so the message closes and the wind-down carries on. "
            "``{tool}`` is the cut call's tool. Empty string restores the "
            "default. Per-tenant overridable."
        ),
    )
    stream_tool_call_cut_enabled: bool = Field(
        default=True,
        description=(
            "Stop reading a model message's stream once it has completed more "
            "tool calls than the admission would run in it: more than "
            "``max_tool_calls_per_turn`` leaves room for, or than the run's "
            "tool-call budget has left. The provider request is closed, so "
            "the model stops generating calls that would only be refused (a "
            "message of over a hundred calls took a minute and the whole "
            "output cap to write). The calls kept are every call the "
            "admission would have run and the first one past them, which is "
            "answered with the usual refusal; nothing the admission would run "
            "is dropped or reordered, the message goes on as one that made "
            "tool calls, and the next message has a limit of its own. A "
            "message within the limits streams exactly as with this off; one "
            "that inherits another's count (the re-ask of a call the output "
            "cap cut, or the resume of the same message), or that comes while "
            "a wind-down is in force, is read to its end. False reads every "
            "stream to its end; the admission still refuses the calls past "
            "the limit."
        ),
    )
    tool_retrieval_name_weight: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "BM25F weight of a tool's name, split into its words, in tool "
            "retrieval. The field weights were chosen together by "
            "cross-validation over a labelled set of English and Russian "
            "queries against a catalogue of about 700 tools; move one and "
            "the others stop being the best fit."
        ),
    )
    tool_retrieval_search_hint_weight: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "BM25F weight of a tool's search_hint in tool retrieval. 1.0 is "
            "the best value with the query-expansion lexicon on; with the "
            "lexicon off (tool_retrieval_lexicon_weight = 0) 2.0 does better, "
            "because the hint is then the only Russian text a tool has. A "
            "heavier hint with the lexicon on lets a host's hinted tools pull "
            "Russian queries away from unhinted third-party tools."
        ),
    )
    tool_retrieval_summary_weight: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "BM25F weight of the first sentence of a tool's description — "
            "the sentence that says what the tool is for."
        ),
    )
    tool_retrieval_description_weight: float = Field(
        default=0.6,
        ge=0.0,
        description=(
            "BM25F weight of the rest of a tool's description after the "
            "first sentence. Lower than the summary: the tail is caveats and "
            "usage notes, which mention other tools' subjects."
        ),
    )
    tool_retrieval_parameters_weight: float = Field(
        default=0.3,
        ge=0.0,
        description=(
            "BM25F weight of a tool's parameter names and parameter "
            "descriptions. Low because parameters such as path or query are "
            "shared by many tools and say little about which one is meant."
        ),
    )
    tool_retrieval_bm25_k1: float = Field(
        default=1.5,
        gt=0.0,
        description=(
            "BM25 term-frequency saturation in tool retrieval: how quickly "
            "repeating a word in a tool's text stops adding to its score."
        ),
    )
    tool_retrieval_bm25_b: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description=(
            "BM25 length normalisation in tool retrieval, 0 (none) to 1 "
            "(full). Kept low so a tool with a long, careful description is "
            "not ranked below a terse one for the same words."
        ),
    )
    tool_retrieval_lexicon_weight: float = Field(
        default=0.5,
        ge=0.0,
        description=(
            "Weight of the English terms a Russian query word is expanded to "
            "through the tool registry's Russian-to-English lexicon, relative "
            "to the query's own terms. 0 turns expansion off. Expansion is "
            "what lets a Russian query reach a tool whose name and "
            "description are English only; values from 0.3 to 1.0 rank "
            "almost identically."
        ),
    )
    tool_retrieval_fusion_rank_constant: int = Field(
        default=60,
        gt=0,
        description=(
            "The k of reciprocal rank fusion, used only when a host supplies "
            "its own tool retriever to combine with the lexical ranking: a "
            "tool at rank r in one ranking contributes 1 / (k + r). Larger "
            "values flatten the difference between the top ranks. 60 is the "
            "value the method was published with."
        ),
    )

 # ----- Compaction ergonomics -----
    compaction_keep_recent_turns: int = Field(
        default=4,
        gt=0,
        description=(
            "Last-N messages kept verbatim across compaction, as long as they fit "
            "compaction_keep_recent_max_ratio of the trigger."
        ),
    )
    compaction_keep_recent_max_ratio: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description=(
            "Share of the compaction trigger the kept tail may hold. The last "
            "compaction_keep_recent_turns messages are kept while they fit it, and "
            "no fewer than compaction_force_keep_recent_turns: recent messages that "
            "carry large tool results are not protected past this bound, so the "
            "part of the prompt a pass cannot change stays below the trigger. The "
            "batch of results just produced is protected on its own."
        ),
    )
    compaction_force_keep_recent_turns: int = Field(
        default=1,
        gt=0,
        description=(
            "Last-N messages kept verbatim when compaction answers a provider "
            "context-window rejection. Smaller than the routine keep window "
            "because the provider has already proven the request does not fit; "
            "the trailing message is the request being recovered."
        ),
    )
    compaction_seeded_turns_first_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), a routine compaction pass (not the recovery "
            "after a provider rejection) takes the turns the session seed "
            "carried in from earlier runs before it touches anything this run "
            "produced: Tier-2 summarising, the fold and the floor each work "
            "through seeded spans first, oldest first, and reach the run's own "
            "spans only when no seeded span is left to take. A seeded span is "
            "never joined with this run's messages, and its replacement keeps "
            "the seed tag, so it is still left out when the run is persisted. "
            "The task, the ledger, reference blocks, the kept tail and the "
            "batch of results the model has not read yet stay protected "
            "either way, and so do the newest seeded turns' final answers (an "
            "assistant message with text and no tool call that closes its "
            "turn, as the seed marks it or, in a turn without a mark, by "
            "its neighbour), up "
            "to compaction_seeded_answers_protected_share of the window: a "
            "routine pass neither summarises them nor replaces them with a "
            "floor digest. This decides the order, not the depth: the pass aims "
            "where it would with every seeded turn counted as part of what it "
            "cannot change, and stops once the prompt is there, so a pass that "
            "one seeded turn satisfies leaves the later ones. A seeded "
            "operator question is the operator's wording "
            "like any other: summarising leaves it whole, and whatever takes it "
            "first — the fold, the floor, or the recovery after a provider "
            "rejection, whatever this setting says — copies it into the "
            "ledger verbatim, in the ledger's earlier-runs section (see "
            "compaction_ledger_seeded_quote_share), before it condenses or "
            "removes it. Without it a routine pass never touches seeded turns "
            "past masking, so a seed that fills most of the window leaves the "
            "run's own tool results to be summarised or removed while the "
            "earlier turns stay whole. Set false to keep every seeded turn "
            "out of the routine tiers (kill-switch). It decides only that "
            "order: how the ledger treats what an earlier run said (a section "
            "of its own, a lower rank, a seed tag on a ledger read only from "
            "seeded messages) follows from the seed tag on a message and "
            "applies whatever this is set to."
        ),
    )
    compaction_seed_min_keep_turns: int = Field(
        default=1,
        ge=0,
        description=(
            "How many of the newest seeded turns a routine pass leaves whole "
            "when compaction_seeded_turns_first_enabled is on. A turn is a "
            "seeded operator message with the answer and tool exchanges that "
            "follow it. The default keeps the previous question and its "
            "answer, which is what a follow-up most often refers to. 0 lets "
            "the pass take every seeded turn; masking and the seed's own "
            "re-masking of its newest turn are not limited by this. Has no "
            "effect on the recovery after a provider rejection, which may "
            "compact any seeded turn."
        ),
    )
    compaction_seeded_answers_protected_share: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "How much of the model context window the final answers of seeded "
            "turns may hold, newest first, while a routine pass leaves them as "
            "they were said (compaction_seeded_turns_first_enabled). An answer "
            "is what a follow-up refers to, and already the short form of its "
            "turn; but answers kept without a bound can hold the prompt over "
            "the trigger by themselves, and then the pass cannot reach its "
            "target without taking this run's own work. The share is a "
            "ceiling: a pass also keeps them only as far as the room under "
            "the trigger (less compaction_seeded_target_margin_ratio of it) "
            "that the overhead, the kept tail and the rest it cannot change "
            "leave, so a large overhead protects fewer answers, or none. "
            "The newest answers are tried first; one that does not fit in the "
            "room left is open to summarising and the floor like any other "
            "seeded span, and the older ones are still tried, so a small older "
            "answer is kept behind a large one. 0 "
            "protects none (apart from the "
            "newest compaction_seed_min_keep_turns turns, which are kept whole "
            "anyway); 1 protects every answer."
        ),
    )
    compaction_seeded_target_margin_ratio: float = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
        description=(
            "When a routine pass is held at the trigger by seeded turns it may "
            "take (the part of the prompt it counts as fixed reaches the "
            "trigger only with them), it aims this fraction of the trigger "
            "below the trigger, not at it: a pass that ends exactly at the "
            "trigger is followed by another on the next iteration. 0 aims at "
            "the trigger."
        ),
    )
    compaction_tracked_tool_names: tuple[str, ...] = Field(
        default=("Write", "Edit", "Read", "Glob", "Grep"),
        description=(
            "Tool names whose calls a manual ``/compact`` checkpoint keeps as "
            "one-line facts after the messages around them are dropped. The "
            "default names a coding backend's file verbs; a backend in another "
            "domain names the calls whose bare fact must outlive compaction "
            "there (what a unit mined, built, or said in a simulation). "
            "Empty means the checkpoint keeps no per-call facts."
        ),
    )
    compaction_failed_max_retries: int = Field(
        default=2,
        ge=0,
        description=(
            "Consecutive failed compaction passes allowed before compaction "
            "gives up, counted apart for proactive and reactive passes. A pass "
            "with nothing eligible is not a failure. Past the bound a proactive "
            "pass suspends proactive compaction until the provider rejects a "
            "request; a reactive pass hands the turn to the output-cap ladder, "
            "or fails the run when no smaller cap is left."
        ),
    )
    compaction_shed_reasoning_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), Tier-1 compaction strips "
            "Message.reasoning_content (re-emitted chain-of-thought) from "
            "assistant turns older than compaction_keep_recent_turns. Prior "
            "turns' raw thinking is single-turn scaffolding the model never "
            "needs to re-read, but it is heavy uncompactable bloat on a small "
            "window. Set false to keep aged reasoning_content verbatim "
            "(kill-switch)."
        ),
    )
    compaction_bound_reference_blocks_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), Tier-1 compaction may compact an OVER-BUDGET "
            "frozen reference block (a single-text non-tool message tagged "
            "compaction_reference=True in metadata — e.g. the executor's "
            "<environment_context>/<memory-context> bootstrap) older than "
            "compaction_keep_recent_turns to a blobbed placeholder, the same "
            "way Tier-1 sheds large tool results. The original task user turn "
            "and recent window are never eligible. Set false to leave reference "
            "blocks uncompactable (kill-switch)."
        ),
    )
    compaction_protect_first_user_turn: bool = Field(
        default=True,
        description=(
            "When true (default), the FIRST user-role turn in history (the "
            "original task) is never eligible for Tier-2 summarisation, so the "
            "verbatim task statement + constraints survive every compaction. "
            "Required for safety once the per-iteration compaction gate makes "
            "compaction fire often. Set false to allow the original task to be "
            "summarised (kill-switch)."
        ),
    )
    compaction_summariser_parallelism: int = Field(
        default=4,
        ge=1,
        le=16,
        description=(
            "How many summariser calls one compaction pass issues at a time. "
            "A pass over a long history is otherwise a chain of sequential "
            "calls, each of them seconds long, while the run sits in "
            "COMPACTING and produces nothing. The cap is what keeps that "
            "chain from becoming an unbounded fan-out at the provider."
        ),
    )
    compaction_summary_min_unit_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "A unit estimated below this many tokens is not sent to the "
            "summariser at all. A summariser writes a sentence or three "
            "whatever it is given, so a small unit comes back no smaller and "
            "the call bought nothing; the net-gain guard discards such a "
            "summary, but only after paying for it. 0 leaves the floor at the "
            "empty-wrapper size, which is the smallest it can ever be. Adjacent "
            "units that are each below the floor are not left alone for that: "
            "they are summarised together, see "
            "compaction_summary_group_max_tokens."
        ),
    )
    compaction_summary_group_max_tokens: int = Field(
        default=6_000,
        ge=0,
        description=(
            "How large a group of adjacent small units Tier 2 may summarise in "
            "one call. A unit below compaction_summary_min_unit_tokens is not "
            "worth a call on its own, but a history can consist of nothing "
            "else: a run of many rounds of one short tool call each has no unit "
            "the floor admits, and without grouping no tier could take a token "
            "off it. Consecutive small units of the same provenance, with "
            "nothing between them, are joined until the next one would pass "
            "this size, and a group that clears the floor is summarised as one "
            "unit. 0 disables grouping."
        ),
    )
    compaction_summary_failed_unit_max_attempts: int = Field(
        default=2,
        ge=1,
        description=(
            "How many passes may try to summarise the same unit and fail — the "
            "provider raised, the request would not fit, or the reply carried "
            "no usable summary — before the run stops paying for that unit. A "
            "unit that fails the same way twice fails the same way every later "
            "pass, and the per-iteration gate would otherwise buy the same "
            "failure once an iteration. The fold tier still gets its turn at it."
        ),
    )
    compaction_fold_enabled: bool = Field(
        default=True,
        description=(
            "When true (default), a third pass folds runs of old compaction "
            "summaries and old operator turns into one consolidated summary. "
            "Tier-2 leaves one summary per tool batch and never re-summarises "
            "one, and it never summarises an operator turn at all, so a long "
            "session accumulates hundreds of small summaries and every "
            "message the operator ever sent until the window is full of them. "
            "The fold keeps the first user turn (the task) and the most recent "
            "operator turns verbatim; older operator instructions survive "
            "inside the fold as exact quotes. Set false to leave those "
            "messages alone (kill-switch)."
        ),
    )
    compaction_fold_min_messages: int = Field(
        default=4,
        ge=2,
        description=(
            "A contiguous run of foldable messages (old summaries and old "
            "operator turns) shorter than this is left alone: folding two or "
            "three summaries costs a summariser call and frees little. Low "
            "enough that a pass which still needs room merges summaries before "
            "the floor has to remove anything."
        ),
    )
    compaction_fold_min_tokens: int = Field(
        default=1_500,
        ge=0,
        description=(
            "A foldable run estimated below this many tokens is left alone, so "
            "an already-folded span is not folded again and again for nothing."
        ),
    )
    compaction_fold_keep_operator_turns: int = Field(
        default=4,
        ge=0,
        description=(
            "How many of the most recent operator turns are never folded, on "
            "top of the protected first user turn: the live instructions the "
            "model is acting on stay verbatim."
        ),
    )
    compaction_fold_max_spans_per_pass: int = Field(
        default=2,
        ge=1,
        description=(
            "How many runs the fold consolidates in one pass. The rest wait "
            "for the next pass, which is what keeps a single COMPACTING pause "
            "short on a history with many foldable runs."
        ),
    )
    compaction_mask_keep_recent_results: int = Field(
        default=8,
        ge=0,
        description=(
            "Tool outputs among this many most recent are never masked by age. "
            "Older outputs of at least compaction_mask_min_tokens are replaced "
            "by a placeholder that names the tool and points at the stored "
            "original, oldest first, when a pass needs the room. This is the "
            "first tier: it needs no model and cannot fail."
        ),
    )
    compaction_mask_keep_reads_pattern: str = Field(
        default=r"(?:^|[\s/\\'\"=:])(?:AGENTS|MEMORY)\.md\b|[/\\]memor(?:y|ies)[/\\][^\s'\"]*\.md\b",
        description=(
            "A regular expression over a tool call's arguments and its result's "
            "path: the outputs of matching calls are never masked by age. The "
            "default matches reads of AGENTS.md and MEMORY.md and of notes in "
            "a memory folder; a host whose agents keep their instructions under "
            "other names adds them. What the agent read there is the "
            "operator's standing knowledge, and masking it minutes after it was "
            "read left the agent asking for what it had just been told. Empty "
            "keeps nothing from the age pass."
        ),
    )
    compaction_mask_min_tokens: int = Field(
        default=300,
        ge=0,
        description=(
            "A tool output smaller than this is not masked by age: its "
            "placeholder would cost nearly as much as the output."
        ),
    )
    compaction_mask_distinct_lines: int = Field(
        default=6,
        ge=0,
        description=(
            "How many of a masked output's distinct lines — lines whose shape, "
            "numbers aside, the output does not repeat — its placeholder keeps "
            "verbatim. They are where an output states a setting, an error or "
            "a result once among repeated log lines. 0 keeps none."
        ),
    )
    compaction_ledger_ratio: float = Field(
        default=0.02,
        gt=0.0,
        le=0.2,
        description=(
            "Budget of the compaction ledger (exact values carried by code out "
            "of compacted spans) as a fraction of model_context_window, "
            "clamped to compaction_ledger_min_tokens..compaction_ledger_max_tokens."
        ),
    )
    compaction_ledger_min_tokens: int = Field(
        default=1_000,
        gt=0,
        description="Floor on the compaction ledger's budget, in tokens.",
    )
    compaction_ledger_max_tokens: int = Field(
        default=6_000,
        gt=0,
        description="Ceiling on the compaction ledger's budget, in tokens.",
    )
    compaction_ledger_seeded_quote_share: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "The most of the compaction ledger's budget that the operator's "
            "words from earlier runs of the session (messages the session seed "
            "carried in) may take, as a fraction of it. They are quoted "
            "verbatim in a section of their own, listed ahead of this run's "
            "words, and get only the room that this run's own quotes, "
            "identifiers, files, open tasks and failures leave unused, up to "
            "this share; the ones that do not fit are named in one omission "
            "line with where their text is kept, and that line and the "
            "section's heading are set aside before this run's values take "
            "their room, so they are never missing from a full ledger. This "
            "run's own values come first for everything else, so a long seeded "
            "session cannot push them out of the ledger. A share too small for "
            "the heading and the line, or 0, leaves earlier runs' questions out "
            "of the ledger (they stay in the transcript and the seed's summary)."
        ),
    )
    compaction_ledger_seeded_quote_min_tokens: int = Field(
        default=1000,
        ge=0,
        description=(
            "The least that the ceiling of the compaction ledger's section for "
            "the operator's words from earlier runs of the session may allow "
            "for the quotes themselves, in tokens, on top of the section's "
            "heading and its omission line. The ceiling is "
            "compaction_ledger_seeded_quote_share of the ledger's budget, and "
            "in a small ledger that is less than one ordinary question (a "
            "quarter of 1,000 tokens): the question is then named in the "
            "omission line and never shown, however much room is free. The "
            "ceiling becomes the larger of the two, so a question of up to "
            "about this size fits whole when the room is free. It reserves "
            "nothing: the quotes still get only what this run's own quotes, "
            "identifiers, files, tasks and failures leave unused, and a "
            "question longer than the room the ledger has left is cut, with "
            "the cut marked. 0 leaves the ceiling at the share; a share of 0 "
            "still leaves earlier runs' questions out of the ledger."
        ),
    )
    compaction_placeholder_preview_chars: int = Field(
        default=240,
        ge=0,
        description=(
            "Max characters of a head/tail preview of the "
            "original content embedded in a compacted tool-result placeholder "
            "so the model knows what was shed and how to re-fetch it (the "
            "originating tool name is also embedded). 0 disables the preview "
            "(blob ref + sha + token count only). The full content remains in "
            "the blob store; v2 has no recall tool yet (deferred), so the "
            "preview + tool name are the recovery breadcrumb."
        ),
    )
    session_memory_running_summary_token_cap: int = Field(
        default=1900,
        ge=0,
        description=(
            "Ceiling, in estimated tokens, on the running summary of a session "
            "(the record of the turns that have left the seed's raw window). "
            "A fold appends what the summariser found new; when the merged "
            "summary is over this cap, whole entries are shed oldest first, "
            "section by section in a fixed order (ARTIFACTS, then later "
            "REQUESTS, then KEY FACTS & IDENTIFIERS, then CONSTRAINTS & "
            "DECISIONS, PENDING / NEXT last), and each section says how many "
            "of its entries it no longer carries. Nothing is cut from the end "
            "by characters, so no section is lost whole. The seed's fold "
            "planner reserves this much of the seed budget for the summary. "
            "0 disables the cap."
        ),
    )
    session_memory_fold_max_output_tokens: int = Field(
        default=1000,
        gt=0,
        description=(
            "Output bound, in the provider's tokens, for one summary fold. A "
            "fold writes only the facts the turns leaving the raw window add "
            "(a few hundred tokens in a tool-heavy chat), never the whole "
            "summary again, so the bound is sized on that delta: it stops a "
            "runaway reply early instead of decoding thousands of tokens the "
            "summary cap would shed at once. Validated to be at most "
            "session_memory_running_summary_token_cap when that cap is set. "
            "The comparison is approximate: the cap is the core's estimate, "
            "calibrated to the provider's count by "
            "token_estimate_calibration, and this bound is the provider's own "
            "count; it guards against a bound far past what can be stored, "
            "not against a few tokens either way. Send the fold with thinking "
            "off, or a reasoning model can spend the bound before it writes."
        ),
    )
    session_memory_pending_max_items: int = Field(
        default=10,
        ge=1,
        description=(
            "Most open items PENDING / NEXT keeps. A chat assistant ends most "
            "answers with an offer, and few of them are ever marked done, so "
            "the list would otherwise only grow and crowd the facts out of "
            "the summary; past this count the oldest open items are dropped "
            "first, and the merge report says how many."
        ),
    )
    session_memory_registry_max_tokens: int = Field(
        default=2000,
        ge=0,
        description=(
            "Ceiling, in estimated tokens, on the artifact registry block a "
            "seed carries (the files the session wrote, with their last "
            "content). Over it, snapshots give way oldest file first: to the "
            "path, the size and a short head, then to the path alone, then "
            "the oldest paths are counted instead of listed. The fold planner "
            "reserves this much of the seed budget for the registry, so it is "
            "also what keeps a coding session's files from making every run "
            "fold. 0 carries no registry."
        ),
    )
    session_memory_registry_head_chars: int = Field(
        default=240,
        ge=0,
        description=(
            "Characters of a file's content the registry keeps when the "
            "snapshot no longer fits session_memory_registry_max_tokens."
        ),
    )
    session_memory_head_protect_turns: int = Field(
        default=1,
        ge=0,
        description=(
            "How many leading TURNS of a session the seed always carries "
            "raw, ahead of the summary — the user's first request, the answer "
            "and its tool calls (results masked like any older turn). Counted "
            "in turns, not messages: a first turn that calls a tool is four "
            "messages or more and a message count never protected it. These "
            "turns are never folded into the summary. 0 disables head "
            "protection."
        ),
    )
    session_memory_head_max_tokens: int = Field(
        default=3000,
        ge=0,
        description=(
            "Largest masked size, in estimated tokens, of the protected head. "
            "Leading turns are protected only while their masked size stays "
            "within this; a turn past it is folded like any other. An absolute "
            "number rather than a share of the seed budget, because the "
            "budget changes with each run's message and the head must not "
            "come and go with it."
        ),
    )
    session_seed_full_turns: int = Field(
        default=1,
        ge=0,
        description=(
            "How many of the newest prior turns the seed carries with their "
            "tool exchanges in full. Older turns keep every user and assistant "
            "word and every tool call; their long tool results become a short "
            "placeholder (tool, size, the lines the masking rule keeps, a "
            "head), their images and reasoning are dropped and long call "
            "arguments are cut to a head. The fold planner keeps room for the "
            "full turns: it folds older turns early rather than cut them, as "
            "long as the budget can hold them at all."
        ),
    )
    session_seed_mask_batch_turns: int = Field(
        default=1,
        ge=1,
        description=(
            "How many turns cross the masking boundary at once. The seed "
            "carries between session_seed_full_turns and that plus this minus "
            "one turns in full, and masks the older ones in steps of this "
            "many, so the bytes of a turn change form once per step instead "
            "of on every run. The boundary sits at the end of the seed, so a "
            "move costs only the re-read of those turns; 1 suits a window "
            "where two full tool-heavy turns do not fit the seed anyway."
        ),
    )
    session_seed_mask_min_chars: int = Field(
        default=600,
        ge=0,
        description=(
            "Tool results shorter than this many characters are carried whole "
            "in masked turns (their images still go): the placeholder would "
            "cost about what it saves. A placeholder is also never used when "
            "it would be longer than the result it replaces."
        ),
    )
    session_seed_mask_preview_chars: int = Field(
        default=300,
        ge=0,
        description=(
            "Characters of a masked tool result's head kept in its "
            "placeholder, after the lines the masking rule keeps. 0 keeps no "
            "head."
        ),
    )
    session_seed_mask_arg_max_chars: int = Field(
        default=400,
        gt=0,
        description=(
            "In masked turns, a string argument (or key) of a tool call "
            "longer than this is cut to its head and the number of characters "
            "not carried, and a list whose JSON is longer keeps its leading "
            "items and a count of the rest; shorter values (paths, ids) stay "
            "whole and the arguments stay valid JSON. A file a call wrote is still in the "
            "artifact registry, which is built from the run as it happened."
        ),
    )
    session_seed_mask_arg_preview_chars: int = Field(
        default=120,
        ge=0,
        description="Head of a cut tool-call argument kept in a masked turn.",
    )
    session_seed_mask_identifier_lines: int = Field(
        default=8,
        ge=0,
        description=(
            "How many lines carrying an identifier of recognisable shape (a "
            "URL, a UUID, an absolute path, a host:port, a version) the "
            "default masking rule keeps from a masked tool result, on top of "
            "every line that starts with one of "
            "tool_result_stale_trim_protected_prefixes. 0 keeps only the "
            "prefixed lines."
        ),
    )
    session_seed_fold_trigger_ratio: float = Field(
        default=0.9,
        gt=0.0,
        le=1.0,
        description=(
            "Share of the seed budget at which a fold is planned. After a run, "
            "the planner measures what the next seed would carry — the head, "
            "the summary at its cap, the artifact registry, every older turn "
            "after the summary in masked form, and the newest full turns at "
            "their full size when the budget can hold them — and plans a fold "
            "only when that exceeds this share. Below it no summariser call "
            "is made."
        ),
    )
    session_seed_fold_min_turns_between: int = Field(
        default=1,
        ge=0,
        description=(
            "Runs a fold must leave before the next one, counted in turns of "
            "the newest turn's masked size. The planner counts the newest "
            "turn at its full size — folding older turns early so that the "
            "previous turn's tool results reach the next run uncut — only "
            "while the head, the summary at its cap, the registry and that "
            "turn leave room below the trigger for this many more masked "
            "turns; each run turns the newest turn into one of them. A newest "
            "turn too large for that would make every run fold, so it is "
            "counted masked instead and the seed cuts it when the window has "
            "grown. 1 keeps the newest turn uncut whenever that costs at most "
            "a fold every second run; larger values fold less often and cut "
            "large newest turns more often."
        ),
    )
    session_seed_fold_cuts_before_pin: int = Field(
        default=2,
        ge=1,
        description=(
            "Consecutive folds of one single turn that may come back cut off "
            "at the output bound before that turn is pinned: recorded in the "
            "summary's range as not summarised and carried masked from then "
            "on, with no further summariser call for it. The planner halves "
            "its batch for every consecutive fold that did not land, so a "
            "summariser that keeps being cut reaches one turn per fold first."
        ),
    )
    session_seed_pin_release_runs: int = Field(
        default=20,
        ge=1,
        description=(
            "Runs after which a pinned turn — one the summariser was cut off "
            "on repeatedly, carried masked instead of summarised — is folded "
            "again. A pin is also released at once when the summary cap, the "
            "fold output bound or the host's summariser changes, since the "
            "cut-off may not happen again."
        ),
    )
    session_seed_budget_ratio: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description=(
            "Share of the room between the run's fixed overhead (system "
            "prompt, tools, preludes, the new task) and the compaction "
            "trigger that recommend_seed_budget gives the seed. The rest is "
            "the run's own room. The seed's newest full turns are tagged so "
            "that in-run compaction re-masks them first, to exactly the form "
            "the next seed would carry, which hands the run their full minus "
            "masked size back before it touches the run's own work; so the "
            "seed can carry the previous turn uncut without starving a run "
            "that does new tool work."
        ),
    )
    session_seed_run_reserve_min_tokens: int = Field(
        default=6000,
        ge=0,
        description=(
            "Least room, in estimated tokens, that recommend_seed_budget "
            "leaves between the seed and the compaction trigger for the run's "
            "own work, before what re-masking the seeded newest turn hands "
            "back."
        ),
    )
    session_seed_fold_target_ratio: float = Field(
        default=0.6,
        ge=0.0,
        lt=1.0,
        description=(
            "Share of the seed budget a planned fold brings the next seed down "
            "to: the oldest turns the summary does not record are folded until "
            "the rest fits this share (or, while the newest turn is counted in "
            "full, what the head, summary, registry and newest turn need). The gap to session_seed_fold_trigger_ratio is "
            "the hysteresis: the seed then grows by appending for several "
            "turns before the next fold moves its front, which is what lets a "
            "provider's prefix cache serve it. Must be below the trigger."
        ),
    )

 # ----- Loop budget -----
    max_turns_per_run: int = Field(
        default=200,
        gt=0,
        description="Hard cap on assistant turns within one run.",
    )
    run_max_output_tokens_budget: int = Field(
        default=200_000,
        ge=0,
        description=(
            "Cumulative output-token budget for one run. When "
            "the running total of model output tokens (``engine.total_usage."
            "output_tokens``) exceeds this, the run is terminated FAILED with "
            "``reason='run_output_token_budget_exhausted'`` BEFORE it can keep "
            "spiralling into the provider context-length ceiling. This is a "
            "resource bound orthogonal to ``max_turns_per_run`` (a turn cap): a "
            "spiral that re-emits a large truncated Write burns output tokens "
            "every round, so the token budget trips faster than the turn cap on "
            "exactly the runaway-output failure mode. Default 200k output tokens "
            "is generous for any legitimate single run (≈50 full ~4k-token "
            "turns) yet bounds a runaway loop. Set to ``0`` to disable the "
            "budget entirely (turn cap + recovery budgets still bound the run). "
            "Per-tenant overridable."
        ),
    )
    max_data_nesting_depth: int = Field(
        default=MAX_DATA_NESTING_DEPTH,
        gt=0,
        description=(
            "Nesting-depth ceiling for data structures that arrive from the "
            "model — tool-call argument JSON and message / tool-result "
            "metadata. A walk that would go deeper raises a named, catchable error instead "
            "of running the interpreter out of stack: a RecursionError raised "
            "inside a Pydantic validator or a streaming JSON parser unwinds "
            "through the whole run and, at the point it is caught, carries no "
            "indication of where it came from. Applies wherever a "
            "LoopConstants snapshot is in scope; the pure contract "
            "validators and JSON utilities use the identical structural floor "
            "``protocore.constants.MAX_DATA_NESTING_DEPTH``, which is this "
            "field's default. Raise it only for a workload with genuinely deep "
            "payloads, and keep it well under the interpreter's recursion "
            "limit. Per-tenant overridable."
        ),
    )
    leader_tool_call_soft_cap: int = Field(
        default=80,
        ge=0,
        description=(
            "Cumulative number of tool calls the LEADER agent may dispatch in "
            "one run (NOT counting tool calls made inside subagents — those run "
            "in their own engine and are counted against "
            "``subagent_tool_call_soft_cap`` instead). The count is persisted "
            "with the run, so it holds across recoveries, restarts and pods. "
            "It is enforced at admission: of one assistant message's calls only "
            "the first ``min(max_tool_calls_per_turn, calls left in the "
            "budget)`` run, and every call past that is answered as not run "
            "(``tool_call_budget_refusal_text``) without being charged to the "
            "circuit breaker, so the run never dispatches more than the cap and "
            "a parallel batch is trimmed to what is left. The wind-down starts "
            "at the next assistant message: once the running total has reached "
            "the cap (``soft_stop_enabled``) the model is told the budget is "
            "spent, every tool except the terminal one is REMOVED from its "
            "surface, and it must write its answer. Calls to the terminal tool, "
            "and to the tool that seals an open artifact, are admitted during "
            "the wind-down whatever was spent. A call refused after that "
            "is answered with a terminal-only error that names the tool-call "
            "budget as the cause. With ``soft_stop_enabled`` off the cap "
            "withdraws and trims nothing and the run continues past it; the "
            "hard bounds are then ``max_turns_per_run`` and "
            "``run_max_output_tokens_budget``. 0 disables the cap. "
            "Per-tenant overridable."
        ),
    )
    subagent_tool_call_soft_cap: int = Field(
        default=40,
        ge=0,
        description=(
            "Cumulative number of tool calls a SUBAGENT may dispatch within its "
            "delegated run. Same mechanism as ``leader_tool_call_soft_cap``: "
            "checked at the start of each assistant turn, and once reached the "
            "subagent enters the wind-down — every tool is removed except the "
            "terminal one the host configured for it (``expected_terminal_tool``; "
            "a subagent with none keeps no tools) and it must answer from what "
            "it has. "
            "Enforced at admission, like the leader's: only as many of a "
            "message's calls run as the budget has left, and the rest are "
            "answered as not run. Separate from ``leader_tool_call_soft_cap`` "
            "so subagent budgets are tuned independently. 0 disables. "
            "Per-tenant overridable."
        ),
    )
    soft_stop_enabled: bool = Field(
        default=True,
        description=(
            "Master switch for the run wind-down. When a run reaches a bound — "
            "the cumulative tool-call budget, the turn cap, the output-token "
            "budget, the wall-clock deadline, or an upstream that stopped "
            "answering — the runtime notifies the model, REMOVES every tool "
            "from its surface except the terminal one (plus the artifact sealer "
            "while an artifact is open), requires the final answer in prose via "
            "``finalize_prose_gate_enabled``, and ends the run with "
            "``stop_reason='soft_stop'``. All five bounds take the same path, so "
            "'the run was cut short' means one thing and is observable as four "
            "``state_changed`` reasons in order: soft_stop_notified, "
            "soft_stop_tools_withdrawn, soft_stop_finalized, then the terminal "
            "stop. The withdrawal is a change to the tool SURFACE, not advice in "
            "a prompt: the model is not shown a schema it must not call. Set "
            "False and every bound reverts to terminating the run where it is, "
            "with whatever the model had produced by then. Per-tenant "
            "overridable."
        ),
    )
    soft_stop_max_turns: int = Field(
        default=3,
        gt=0,
        description=(
            "Assistant turns granted to the wind-down once it starts, on top of "
            "whatever budget was already spent. It has to be more than one: the "
            "model may need a turn to write the answer, and the prose gate may "
            "spend one refusing a terminal call that arrived without it. Too "
            "large and a run that hit its turn cap keeps going under a different "
            "name; 3 is enough for notify → answer → finalize with one turn of "
            "slack. Only consulted when ``soft_stop_enabled``."
        ),
    )
    soft_stop_notice_text: str = Field(
        default=(
            "[internal control — not part of the reply] The run has reached its "
            "budget ({cause}) and is now closing. Every tool except the "
            "finalizing one has been removed from your surface, so no further "
            "work is possible. Write your final response to the user now, as an "
            "ordinary assistant message in plain prose, in the language of the "
            "conversation: your best answer from what you already have, and "
            "where results are. Say plainly what you could not establish or "
            "finish; do not describe your steps. Then call the terminal tool to "
            "end the run. "
            "[внутреннее управление — не часть ответа] Выполнение достигло "
            "предела ({cause}) и сейчас завершается. Все инструменты, кроме "
            "завершающего, убраны из вашей поверхности, продолжать работу "
            "нельзя. Напишите финальный ответ пользователю сейчас — обычным "
            "сообщением ассистента, простым текстом, на языке диалога: лучший "
            "ответ из уже собранного и где лежат результаты. Прямо укажите, "
            "что выяснить или доделать не удалось; не описывайте шаги. "
            "Затем вызовите терминальный инструмент, чтобы завершить "
            "выполнение."
        ),
        description=(
            "Bilingual (EN+RU) notice injected as one user turn when the wind-down "
            "starts. ``{cause}`` is substituted with which bound was reached "
            "(tool_call_budget / max_turns / output_token_budget / deadline / "
            "provider_error). Bilingual for the same reason the prose-gate repair "
            "text is: a model told to wrap up in a language the conversation is "
            "not in tends to switch languages before it wraps up. Framed as "
            "internal control so a weak model cannot paraphrase it into the "
            "visible answer. Empty string suppresses the message; the withdrawal "
            "and the state events still happen, and the model is then left to "
            "infer the stop from a surface that no longer carries its tools. "
            "Per-tenant overridable."
        ),
    )
    soft_stop_notice_text_provider_error: str = Field(
        default=(
            "[internal control — not part of the reply] This run is closing "
            "because the model endpoint failed: the requests it was sent were "
            "refused or came back with nothing usable, and the retries are "
            "spent. This is not a budget limit; earlier requests may have "
            "consumed tokens and time. Do not claim otherwise, and do not "
            "present this as a limit you hit. The operator has already been "
            "shown the provider's own error, so your reply is not the only "
            "trace of it. Write one short final message, as an ordinary "
            "assistant message in plain prose, in the language of the "
            "conversation: say plainly that the model provider failed and the "
            "task could not be completed. Report only work that actually "
            "happened in this run; if none happened, say exactly that rather "
            "than summarising anything. Then call the terminal tool to end the "
            "run. "
            "[внутреннее управление — не часть ответа] Выполнение завершается "
            "из-за сбоя эндпоинта модели: запросы к нему были отклонены или "
            "вернули непригодный ответ, попытки повтора исчерпаны. Это не "
            "предел бюджета, но предыдущие запросы могли расходовать токены и "
            "время — не утверждайте обратное и не выдавайте это за достигнутое "
            "ограничение. Пользователю уже показана собственная ошибка "
            "провайдера, ваш ответ — не единственный её след. Напишите одно "
            "короткое финальное сообщение обычным текстом, на языке диалога: "
            "прямо скажите, что произошёл сбой провайдера и задачу завершить "
            "не удалось. Упоминайте только ту работу, которая действительно "
            "была сделана в этом выполнении; если её не было — так и "
            "напишите, а не пересказывайте несделанное. Затем вызовите "
            "терминальный инструмент, чтобы завершить выполнение."
        ),
        description=(
            "The wind-down notice used when the cause is ``provider_error``. It "
            "exists because the general notice says the run reached its BUDGET, "
            "and a model told that after an upstream failure writes a closing "
            "summary of work it never did: it believes it spent turns it was "
            "never given. The cause is the one thing the notice has to get "
            "right, so the cause that is not a budget carries its own text. "
            "Empty string falls back to ``soft_stop_notice_text``. Per-tenant "
            "overridable."
        ),
    )
    soft_stop_notice_text_deadline: str = Field(
        default=(
            "[internal control — not part of the reply] The run has reached its "
            "wall-clock time limit and is now closing. This is not a token or "
            "tool budget: the time allowed for this run is up. Every tool except "
            "the finalizing one has been removed from your surface, so no "
            "further work is possible. Write your final response to the user "
            "now, as an ordinary assistant message in plain prose, in the "
            "language of the conversation: your best answer from what you "
            "already have, and where results are. Say plainly what you could not "
            "establish or finish; do not describe your steps. Then call the "
            "terminal tool to end the run. "
            "[внутреннее управление — не часть ответа] Выполнение достигло "
            "предела по времени и сейчас завершается. Это не предел по токенам "
            "или вызовам инструментов: закончилось отведённое на выполнение "
            "время. Все инструменты, кроме завершающего, убраны из вашей "
            "поверхности, продолжать работу нельзя. Напишите финальный ответ "
            "пользователю сейчас — обычным сообщением ассистента, простым "
            "текстом, на языке диалога: лучший ответ из уже собранного и где "
            "лежат результаты. Прямо укажите, что выяснить или доделать не "
            "удалось; не описывайте шаги. Затем вызовите терминальный "
            "инструмент, чтобы завершить выполнение."
        ),
        description=(
            "The wind-down notice used when the cause is ``deadline``. The run "
            "really did run out of something and has work to answer from, so it "
            "asks for the same answer as ``soft_stop_notice_text``; it names the "
            "wall clock rather than a budget because a model told it spent a "
            "budget explains the stop by the wrong bound. Empty string falls "
            "back to ``soft_stop_notice_text``. Per-tenant overridable."
        ),
    )
    soft_stop_notice_text_model_no_progress: str = Field(
        default=(
            "[internal control — not part of the reply] The model returned "
            "reasoning repeatedly without an answer or a tool call, and the "
            "recovery attempts are spent. This is a failure of the model's "
            "output, not of the endpoint and not a budget limit; the requests "
            "did consume tokens and time. Every tool except the finalizing one "
            "has been removed from your surface. Write one short final message, "
            "as an ordinary assistant message in plain prose, in the language of "
            "the conversation: the verified results of this run, if any, what "
            "remains unfinished, and that the model stopped making progress. "
            "Then call the terminal tool to end the run. "
            "[внутреннее управление — не часть ответа] Модель несколько раз "
            "вернула рассуждения без ответа и без вызова инструмента, попытки "
            "восстановления исчерпаны. Это сбой вывода модели, а не эндпоинта и "
            "не предел бюджета; запросы расходовали токены и время. Все "
            "инструменты, кроме завершающего, убраны из вашей поверхности. "
            "Напишите одно короткое финальное сообщение обычным текстом, на "
            "языке диалога: проверенные результаты этого выполнения, если они "
            "есть, что осталось незавершённым и что модель перестала "
            "продвигаться. Затем вызовите терминальный инструмент, чтобы "
            "завершить выполнение."
        ),
        description=(
            "The wind-down notice used when the cause is ``model_no_progress`` — "
            "the model kept returning reasoning with neither an answer nor a "
            "tool call. The endpoint answered every request, so the provider "
            "text (which tells the model the endpoint failed) would have it "
            "report an outage that did not happen. Empty string falls back to "
            "``soft_stop_notice_text``. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_text: str = Field(
        default=(
            "tool '{tool}' execution blocked: [terminal-only mode: {reason} — "
            "call {terminal_tool} now with your best-evidence answer]"
        ),
        description=(
            "What a call the wind-down refuses is answered with, when the run has "
            "a terminal tool. The call is refused because the surface was "
            "withdrawn when a bound was reached — the model reaches it from a "
            "stale schema in its own context — and a bare \"not permitted\" would "
            "leave it guessing. ``{tool}`` is the refused tool, ``{reason}`` the "
            "bound that ended the run (``soft_stop_refusal_reason_<cause>``), "
            "``{terminal_tool}`` the one tool still callable. Empty string "
            "restores the default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_text_no_terminal: str = Field(
        default=(
            "tool '{tool}' execution blocked: [the run is finishing ({reason}) "
            "and no tools remain — answer now, in plain text, with what you "
            "have already gathered]"
        ),
        description=(
            "What a call the wind-down refuses is answered with, when the run has "
            "NO terminal tool: such a run ends by writing its answer, so there "
            "is nothing left to call and the model has to be told to answer "
            "instead. Placeholders as in ``soft_stop_refusal_text`` except "
            "``{terminal_tool}``, which does not apply. Empty string restores "
            "the default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason: str = Field(
        default="the run is winding down",
        description=(
            "The ``{reason}`` given to a refused call when the wind-down names "
            "no known cause (a snapshot written by a build that kept none). A "
            "per-cause reason has its own default and does not fall back to "
            "this one. Empty string restores the default. Per-tenant "
            "overridable."
        ),
    )
    soft_stop_refusal_reason_tool_call_budget: str = Field(
        default="tool-call budget spent",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the tool-call budget was spent. Empty string restores "
            "this default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason_max_turns: str = Field(
        default="turn limit reached",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the turn limit was reached. Empty string restores "
            "this default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason_output_token_budget: str = Field(
        default="output-token budget spent",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the output-token budget was spent. Empty string restores "
            "this default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason_deadline: str = Field(
        default="wall-clock deadline reached",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the wall-clock deadline was reached. Empty string restores "
            "this default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason_provider_error: str = Field(
        default="the model provider stopped answering",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the model provider failed. Empty string restores "
            "this default. Per-tenant overridable."
        ),
    )
    soft_stop_refusal_reason_model_no_progress: str = Field(
        default="the run stopped making progress",
        description=(
            "The ``{reason}`` of a refused call when the wind-down began because "
            "the model kept returning reasoning with neither an answer nor a "
            "tool call. Empty string restores this default. Per-tenant "
            "overridable."
        ),
    )
    run_tool_call_ledger_max_entries: int = Field(
        default=500,
        ge=0,
        description=(
            "How many dispatched tool calls one run records in its ledger — "
            "the ordered ``{seq, name, ok}`` list the runtime writes AT the "
            "dispatch. It exists because history cannot answer the question: "
            "compaction replaces a turn with prose about it and keeps none of "
            "the tool names, so a run long enough to be compacted loses the "
            "record of its own work, and the user is shown whatever handful of "
            "calls happened to survive. Past this many entries the tail is "
            "dropped and a truncation flag is set, so the ledger stays bounded "
            "and a reader is never misled about it being complete. 500 covers "
            "any run that is not already pathological. 0 keeps no ledger at "
            "all. Per-tenant overridable."
        ),
    )
    tool_timeout_seconds: int = Field(
        default=90,
        gt=0,
        description="Per-tool dispatch wall-time cap.",
    )
    tool_cancel_drain_seconds: float = Field(
        default=2.0,
        gt=0,
        description=(
            "#6 cancel propagation — bounded wait the core tool dispatcher "
            "(``tool_dispatch.py``) gives a cancelled in-flight tool task to "
            "unwind after a run-level cancel fires. When the per-run cancel "
            "``asyncio.Event`` (``RunScopedState.cancel_event``) is SET while a "
            "tool is mid-flight, the dispatcher cancels the tool task and waits "
            "up to this long for it to settle (so the ``Agent`` tool's subagent "
            "teardown can run) before raising ``CancelledError`` to unblock the "
            "leader. Bounds the worst-case extra delay between cancel and the "
            "leader unblocking. Mirrors the subagent runner's stale-abort drain."
        ),
    )

 # ----- Skill / context ratios -----
    loaded_skills_ratio: float = Field(
        default=0.04,
        gt=0.0,
        le=1.0,
        description="Loaded skill bodies budget as fraction of context window.",
    )
    tool_definitions_ratio: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description=(
            "Tool definitions budget as fraction of context window. Enforced "
            "by tool_deferral_mode 'auto': a surface over it holds back "
            "declared tool groups. A quarter, because advertising every tool "
            "was measured to answer at least as well as searching for them "
            "for as long as the definitions fit; the budget exists to stop "
            "the definitions from crowding out the conversation, not to "
            "keep the list short."
        ),
    )
    user_context_ratio: float = Field(
        default=0.01,
        gt=0.0,
        le=1.0,
        description="User context block (cwd/env/project rules) budget fraction.",
    )
    max_skills_per_run: int = Field(
        default=4,
        gt=0,
        description="Hard cap on loaded skill bodies per run.",
    )

 # ----- Compaction LLM call caps -----
    compaction_summary_max_output_tokens: int = Field(
        default=2_048,
        gt=0,
        description=(
            "Ceiling on the output budget of one per-span summary, in tokens. "
            "The budget itself is compaction_summary_ratio of what the summary "
            "replaces, floored at compaction_summary_min_output_tokens; the "
            "request is sent with twice the budget so a model that overshoots "
            "is trimmed by the section clamp, at line boundaries, rather than "
            "cut by the provider mid-sentence."
        ),
    )
    compaction_summary_ratio: float = Field(
        default=0.2,
        gt=0.0,
        le=1.0,
        description=(
            "Output budget of a summary as a fraction of the tokens it "
            "replaces. Proportional so a small span is not asked for an essay "
            "and a large one is not squeezed into a line."
        ),
    )
    compaction_summary_min_output_tokens: int = Field(
        default=256,
        gt=0,
        description=(
            "Floor on a summary's output budget, so a small span still has "
            "room for the exact values it carries. Never above the ceiling of "
            "the kind of call it is."
        ),
    )
    compaction_summariser_input_max_tokens: int = Field(
        default=12_000,
        gt=0,
        description=(
            "Ceiling on what one summariser call is shown, in tokens, and never "
            "more than a quarter of model_context_window. A span larger than "
            "this is rendered with its tool outputs cut at line boundaries "
            "until it fits, so the summariser can always run, including right "
            "after the provider refused a request as too long."
        ),
    )
    compaction_summary_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        description=(
            "Deadline for one summariser call. A call past it is abandoned and "
            "counted as a failed summary, which compaction treats as a normal "
            "outcome: the span stays, or the deterministic floor takes it."
        ),
    )
    compaction_summary_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description=(
            "Sampling temperature for the compaction-LLM summariser. "
            "Low value (0.2) keeps summaries deterministic + consistent."
        ),
    )
    compaction_fold_max_output_tokens: int = Field(
        default=3_000,
        gt=0,
        description=(
            "Ceiling on the output budget of one fold (a merge of earlier "
            "summaries), in tokens. Larger than the per-span ceiling because a "
            "fold stands for many spans at once. The budget is still "
            "compaction_summary_ratio of what the fold replaces."
        ),
    )

 # ----- Skill body capping -----
    skill_body_chars_per_token: int = Field(
        default=4,
        gt=0,
        description=(
            "Chars-per-token heuristic used to soft-cap a loaded skill "
            "body to the per-skill token budget (Latin-prose baseline)."
        ),
    )

 # ----- LLM output cap -----
    llm_output_max_tokens_ratio: float = Field(
        default=0.25,
        gt=0.0,
        le=1.0,
        description=(
            "Fraction of ``max_context`` used as ``LLMRequest.max_tokens`` "
            "for assistant-stream calls (default 0.25 — i.e. quarter of "
            "the window reserved for output)."
        ),
    )
    llm_output_min_tokens: int = Field(
        default=4096,
        gt=0,
        description=(
            "The output budget the compaction trigger keeps back for the "
            "answer, when it is smaller than llm_output_max_tokens_ratio of the "
            "window. Every request is fitted to the window — its output cap is "
            "cut to what the prompt leaves — so the trigger only has to leave "
            "room for a usable answer, not for the whole configured cap."
        ),
    )
    context_overflow_retry_output_ratio: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description=(
            "Fraction of the rejected assistant output cap used for each bounded "
            "corrective retry after a context-window rejection. An exact provider "
            "prompt measurement may permit one retry before compaction; otherwise "
            "recovery compacts history first and then repeatedly lowers the cap."
        ),
    )
    context_overflow_retry_max_attempts: int = Field(
        default=13,
        ge=1,
        description=(
            "Maximum number of strictly smaller assistant output caps attempted "
            "for one message after context-window rejections. The default permits "
            "halving an 8192-token cap down through the one-token floor."
        ),
    )
    pinned_tool_max_count: int = Field(
        default=15,
        gt=0,
        description=(
            "Most tools a run keeps loaded after discovering them (through "
            "ToolSearch, or by calling a tool that was not advertised). Over "
            "it, the least recently used are unloaded — only where the "
            "prompt prefix is rebuilt anyway, at compaction and at the start "
            "of a run, never between two requests of one run."
        ),
    )
    tool_surface_forced_pins: tuple[str, ...] = Field(
        default=("Agent", "Read", "Write", "Edit", "Bash", "Glob", "Grep"),
        description=(
            "Core tools ALWAYS present in the per-turn surface, bypassing the "
            "BM25 clip (cause-#3 fix). Universal + dashboard-tunable per "
            "tenant. The host builds ``ToolVisibilityPolicy.forced_pinned`` "
            "from this list so delegation plus the six core file tools survive "
            "even a Russian prompt that shares zero tokens with the English tool names "
            "(measured: a Russian query scores zero against every "
            "BM25 score 0.0 → surface collapses to ZERO tools → the model "
            "proses a leaked ``<finalization_contract>`` instead of acting). "
            "Pinning these restores ``[Agent, Bash, Edit, Glob, Grep, Read, Write]`` "
            "for every prompt — keeping direct work and subagent dispatch discoverable "
            "without prompt-level tool-routing instructions. "
            "Set empty to disable the floor (NOT recommended; the catastrophic "
            "no-tools-on-RU failure recurs)."
        ),
    )
    agent_deep_plan_include_summary: bool = Field(
        default=False,
        description=(
            "Deep-mode SGR ``plan`` tool: when True the forced plan schema "
            "gains a short human-readable ``reasoning_summary`` (<=280 chars) "
            "field, surfaced in the ``reasoning_step`` event for a one-line UI "
            "trace. Default False — native CoT already carries the 'why' "
            "(~410-430 chars measured), so the lean schema "
            "{plan, next_tool, task_complete} is the cheapest enforcing shape "
            "(195 plan tokens vs 252 full)."
        ),
    )
    agent_finalize_tool_as_terminal: bool = Field(
        default=True,
        description=(
            "When True, the host executor "
            "sets ``QueryEngineConfig.expected_terminal_tool='Finalize'`` for "
            "both fresh-start and resumed engines, force-pins the ``Finalize`` "
            "tool into the leader surface, AND arms the terminal-tool nudge "
            "(forces ``terminal_tool_nudge_enabled`` True for the run) so a "
            "prose final attempt without a prior ``Finalize`` is repaired and "
            "the gate latches on ``Finalize``. Default True: a model that "
            "recalls perfectly then narrates "
            "'Now let me write this file' and fires 0 tools otherwise slips "
            "through the no-tool end_turn branch and is scored a silent empty. "
            "Arming the nudge by default closes that gap universally — strong "
            "models already finish via the terminal tool, so it is a no-op for "
            "them. Per-tenant overridable (set False to restore the legacy "
            "``leader_config.expected_terminal_tool`` contract). Distinct from "
            "``finalization_gate_enabled`` (which only verifies declared "
            "deliverables); this flag controls the terminal-tool MECHANISM. "
            "The executor arms the nudge so the contract is self-contained — "
            "the standalone core default of ``terminal_tool_nudge_enabled`` "
            "stays False."
        ),
    )

 # ----- Tool-dispatch consecutive same-error cap -----
    tool_dispatch_consecutive_error_cap: int = Field(
        default=4,
        ge=2,
        description=(
            "Per-run cap on consecutive identical tool errors. "
            "Empirical research found the leader can retry an "
            "IDENTICAL failed tool call up to 200 times (e.g. Write storms). Default "
            "4 allows up to 3 retries; the 4th identical (tool_name, "
            "normalised error) tuple is intercepted by the dispatcher and "
            "surfaced as ``DispatchErrorKind.consecutive_error_cap`` with "
            "guidance to try a different tool or argument shape. The streak "
            "resets when the (tool, error_signature) changes or when the "
            "tool succeeds. Floor ``ge=2`` prevents pathological values "
            "(``1`` would reject the very first error)."
        ),
    )
    tool_dispatch_string_type_terminal_cap: int = Field(
        default=3,
        ge=2,
        description=(
            "Separate per-run cap on consecutive Pydantic ``string_type`` "
            "validation errors on the SAME tool. Analysis showed models "
            "can loop for extended periods emitting ``Write {content: [array]}`` "
            "repeatedly. The mainline coercion validator on "
            "``WriteInput.content`` / ``AppendFileInput.content`` / "
            "``BashInput.command`` handles common shapes silently, but if "
            "a model produces an uncoercible value (e.g. ``content=None`` "
            "after stripping required field) we still get ``string_type``. "
            "Once the streak crosses this cap the dispatcher rewrites the "
            "error to ``DispatchErrorKind.consecutive_error_cap`` with a "
            "stronger terminal guidance string instructing the model to "
            "stop retrying the same shape. Independent of "
            "``tool_dispatch_consecutive_error_cap`` so operators can tune "
            "the schema-shape failure mode separately from generic "
            "execution loops. Default 3 ensures the string_type-specific "
            "TERMINAL guidance fires BEFORE the generic "
            "``tool_dispatch_consecutive_error_cap`` (default 4) wraps "
            "the error with vague ``try a different tool or argument "
            "shape`` guidance. Floor ``ge=2`` prevents pathological values."
        ),
    )
    sandbox_down_system_message_threshold: int = Field(
        default=3,
        gt=0,
        description=(
            "How many failures in a row that say the way out to a tool is "
            "down — not that the call was wrong — before the run tells the "
            "model to reach its goal by another route. Which failures those "
            "are is the host's verdict, not a wording this runtime reads: it "
            "asks the bound classifier, and a run of such verdicts on one "
            "tool collapses to a single error signature however differently "
            "each attempt was worded. Without that collapse a run can spend "
            "its whole budget retrying a tool whose transport is gone, "
            "dozens of failed calls deep, because every failure looks new to "
            "a counter that tells errors apart by their text. Independent of "
            "``tool_dispatch_consecutive_error_cap`` so operators can fire "
            "this nudge earlier than the generic cap. The streak resets on a "
            "successful tool call or on any other error, so a brief outage "
            "does not lock the model out of the tool for the rest of the run."
        ),
    )
    tool_disabled_refusal_text: str = Field(
        default=(
            "tool '{tool}' is disabled for the rest of this run after {count} "
            "consecutive failures"
        ),
        description=(
            "What a call to a tool the repeated-error breaker disabled is "
            "answered with (``max_consecutive_tool_errors``). The tool is out of "
            "the run for good, which is a different fact from a deny list the "
            "operator maintains, and the model has to read it as one. ``{tool}`` "
            "is the tool, ``{count}`` the streak length that tripped the breaker "
            "for it. Empty string restores the default. Per-tenant overridable."
        ),
    )
    tool_disabled_refusal_text_no_count: str = Field(
        default="tool '{tool}' is disabled for the rest of this run after repeated failures",
        description=(
            "The same refusal as ``tool_disabled_refusal_text`` for a tool whose "
            "tripping streak length was not recorded (a snapshot written by a "
            "build that kept none). Empty string restores the default. "
            "Per-tenant overridable."
        ),
    )
    max_consecutive_tool_errors: int = Field(
        default=3,
        ge=2,
        description=(
            "Repeated-tool-error circuit breaker — per-run cap on consecutive failures of the "
            "SAME tool with the SAME error CLASS (``DispatchErrorKind``) before "
            "the runtime HARD-STOPS offering AND allowing that tool for the "
            "rest of the run. Distinct from "
            "``tool_dispatch_consecutive_error_cap`` (which only rewrites the "
            "surfaced error to ``consecutive_error_cap`` and tells the model to "
            "'try a different tool/argument' — useless when the tool can NEVER "
            "succeed, e.g. the ``/project`` Read/Grep/Glob/List tools raising "
            "``project knowledge is not attached`` on a non-project session). "
            "Once a tool crosses this cap the core loop adds it to a per-run "
            "circuit-broken set (unioned into ``ToolVisibilityPolicy.blocked`` "
            "so it vanishes from the advertised surface AND is denied at "
            "dispatch) and injects ONE bounded corrective user turn forcing "
            "convergence (answer from the conversation / finalize). Universal — "
            "also dampens any repeated hard-error storm, not just ``/project``. "
            "The streak resets when the (tool, error_class) changes or the tool "
            "succeeds. Default 3 trips on the 3rd identical failure (after 2 "
            "retries); floor ``ge=2`` prevents tripping on the very first "
            "error. NOT catalog/``_FIELD_MAP``-backed (mirrors "
            "``tool_dispatch_consecutive_error_cap``): the Pydantic default "
            "governs at runtime, so changing it here takes effect without a "
            "catalog migration."
        ),
    )

 # ----- LLM recovery loops -----
    max_output_recovery_rounds: int = Field(
        default=3,
        ge=0,
        description=(
            "Max consecutive ``finish_reason='length'`` recovery rounds "
            "before terminal FAILED. Each round synthesises a "
            '\"Resume directly from where you left off, without preamble or '
            'repetition.\" continuation prompt and re-opens the LLM stream. '
            "Set to ``0`` to disable recovery entirely. Shared counter — "
            "text-only truncation AND mid-tool-call truncation each debit the "
            "same per-message budget."
        ),
    )
    tool_call_max_input_chunk_bytes: int = Field(
        default=1024,
        gt=0,
        description=(
            "Soft hint embedded in the truncated-tool-call recovery message. "
            "When a tool call is truncated mid-stream, the agent is instructed "
            "to split outputs into chunks of this size. "
            "Default tightened from 4096 → 1024 after analysis showed Qwen3.5's per-turn "
            "output budget on planning / long_context prompts is "
            "~3000-4000 tokens, so a single Write with ``content`` > 2 KB "
            "reliably truncates. 1024 chars (~20 lines of typical code or "
            "markdown) almost always fits in one tool call and gives the "
            "model a concrete, achievable chunk target."
        ),
    )
    tool_call_max_truncation_recoveries_per_message: int = Field(
        default=4,
        gt=0,
        description=(
            "Per-message budget for the ``args_partial_truncated`` + "
            "``finish_reason='stop'`` recovery branch. Without a cap, a model "
            "stuck in a ``{`` + stop loop would consume one outer iteration per "
            "recovery round until ``max_turns_per_run`` fires. Mirrors the "
            "``max_output_recovery_rounds`` guard pattern. When exhausted, the "
            "loop emits a terminal "
            ":class:`~protocore.contracts.errors.LLMProviderError` so the "
            "agent does not infinite-loop on a misbehaving model. Counter lives "
            "on :class:`~protocore.runtime.query_engine.QueryEngine` as "
            "``_tool_call_truncated_recovery_count`` and resets every new "
            "message via ``reset_recovery_state``. Default 4 allows a fresh "
            "~3-chunk split after the model internalises the directive recovery "
            "message."
        ),
    )
    write_chunk_token_budget: int = Field(
        default=1500,
        gt=0,
        description=(
            "Safe per-call CONTENT token budget the runtime tells the model to "
            "use when it must chunk a large file write. When a mutation tool "
            "call (Write/Edit/AppendFile) is truncated at the output cap, the "
            "chunk-recovery message instructs the model to write the file as "
            "Write(header, <= this many content tokens) -> AppendFile(chunk) "
            "-> FinalizeFile. Empirically a single full-document Write of a "
            "~30 KB article truncates at a 4096 output cap, while chunked "
            "Write+AppendFile completes reliably; this budget is the per-chunk "
            "content target so a chunk + its JSON envelope fits well under any "
            "sane output cap (~1500 tokens ≈ 6 KB of text). Surfaced as "
            "``{chunk_budget_tokens}`` in the recovery message; "
            "tenant-overridable so operators can tune it to their model's "
            "per-call output ceiling."
        ),
    )
    truncation_chunk_recovery_message_en: str = Field(
        default=(
            "Your `{tool_name}` call writing to `{path}` was TRUNCATED — the "
            "model output budget ran out before the file content finished, so "
            "the call is INCOMPLETE and was NOT applied (the file was not "
            "written). The content is too large for one call. Action — write "
            "`{path}` in CHUNKS using this exact protocol, and DO NOT retry the "
            "same oversized `{tool_name}`:\n"
            "1. `Write(path=\"{path}\", content=<first chunk, at most "
            "~{chunk_budget_tokens} tokens>)` — the opening of the file.\n"
            "2. `AppendFile(path=\"{path}\", content=<next chunk>)` — repeat for "
            "each subsequent chunk until the whole file is emitted.\n"
            "3. `FinalizeFile(path=\"{path}\")` — once, when the file is "
            "complete.\n"
            "Re-generate the content from the beginning, split across chunks "
            "now.{mid_chunked_note_en}"
        ),
        description=(
            "English half of the structured chunk-recovery message the runtime "
            "injects when a mutation tool call is truncated at the output cap "
            "(under ANY ``finish_reason``). Names the PATH, the per-call chunk "
            "budget (``{chunk_budget_tokens}`` from ``write_chunk_token_budget``), "
            "and the explicit Write -> AppendFile -> FinalizeFile protocol. "
            "Placeholders: ``{tool_name}``, ``{path}``, ``{chunk_budget_tokens}``, "
            "``{mid_chunked_note_en}`` (a stronger 'you already started chunking "
            "this file, continue with AppendFile' directive filled in on a repeat "
            "truncation of the same path). Production is RU+EN so both halves are "
            "emitted together (EN first). Tenant-overridable."
        ),
    )
    truncation_chunk_recovery_message_ru: str = Field(
        default=(
            "Ваш вызов `{tool_name}`, записывающий в `{path}`, был ОБРЕЗАН — "
            "у модели закончился output budget до того, как контент файла "
            "завершился, поэтому вызов НЕПОЛНЫЙ и НЕ был применён (файл не "
            "записан). Контент слишком большой для одного вызова. Действие — "
            "запишите `{path}` ЧАНКАМИ по этому протоколу и НЕ повторяйте тот же "
            "огромный `{tool_name}`:\n"
            "1. `Write(path=\"{path}\", content=<первый чанк, максимум "
            "~{chunk_budget_tokens} токенов>)` — начало файла.\n"
            "2. `AppendFile(path=\"{path}\", content=<следующий чанк>)` — "
            "повторяйте для каждого следующего чанка, пока весь файл не будет "
            "записан.\n"
            "3. `FinalizeFile(path=\"{path}\")` — один раз, когда файл завершён.\n"
            "Сгенерируйте контент заново с начала, разбив на чанки."
            "{mid_chunked_note_ru}"
        ),
        description=(
            "Russian half of the structured chunk-recovery message. Same "
            "placeholders as ``truncation_chunk_recovery_message_en`` "
            "(``{tool_name}``, ``{path}``, ``{chunk_budget_tokens}``, "
            "``{mid_chunked_note_ru}``). Emitted together with the EN half "
            "(EN first, RU second). Tenant-overridable."
        ),
    )
    truncation_chunk_recovery_mid_chunked_note_en: str = Field(
        default=(
            " NOTE: you have ALREADY started chunking `{path}` — do NOT start "
            "over with `Write`; continue from where you stopped using "
            "`AppendFile`, then `FinalizeFile`."
        ),
        description=(
            "English ``{mid_chunked_note_en}`` directive appended to the "
            "chunk-recovery message when the SAME path is truncated AGAIN "
            "after chunking already began (tracked per-run). Steers the model "
            "to AppendFile instead of re-Writing. Empty on the first truncation "
            "of a path. Tenant-overridable."
        ),
    )
    truncation_chunk_recovery_mid_chunked_note_ru: str = Field(
        default=(
            " ВНИМАНИЕ: вы УЖЕ начали разбивать `{path}` на чанки — НЕ "
            "начинайте заново с `Write`; продолжайте с того места, где "
            "остановились, через `AppendFile`, затем `FinalizeFile`."
        ),
        description=(
            "Russian ``{mid_chunked_note_ru}`` directive "
            "(twin of ``truncation_chunk_recovery_mid_chunked_note_en``)."
        ),
    )
    truncation_chunk_recovery_repeat_budget_divisor: int = Field(
        default=2,
        ge=1,
        description=(
            "when a content-mutation write to a path is "
            "truncated AGAIN before any chunk has SUCCESSFULLY been written (no "
            "Write/AppendFile to that path has landed yet), the recovery message "
            "keeps the FIRST-message protocol (start with `Write(header)`) — it "
            "must NEVER tell the model to `AppendFile` a file that does not exist "
            "yet — but LOWERS the header chunk budget so the next header attempt "
            "is smaller than the one that just truncated. The surfaced "
            "``{chunk_budget_tokens}`` is ``write_chunk_token_budget`` integer-"
            "divided by this divisor once per prior no-success recovery prompt "
            "for that path, floored at "
            "``truncation_chunk_recovery_min_chunk_token_budget``. Default 2 "
            "halves the budget each repeat. 1 disables the reduction (constant "
            "budget). Tenant-overridable."
        ),
    )
    truncation_chunk_recovery_min_chunk_token_budget: int = Field(
        default=256,
        gt=0,
        description=(
            "floor for the lowered header chunk budget when "
            "a write keeps truncating before any successful chunk (see "
            "``truncation_chunk_recovery_repeat_budget_divisor``). The surfaced "
            "``{chunk_budget_tokens}`` never drops below this, so the model is "
            "always asked for a non-trivial first chunk. Must be > 0 and is "
            "clamped to at most ``write_chunk_token_budget``. Tenant-overridable."
        ),
    )
 # ----- Large-file convergence (runtime-driven stall-aware
 # forced convergence). A weak local model at a small output cap writes one
 # header then idle-inspects via non-mutation calls, never appending/finalizing.
 # The runtime detects stalled BYTE PRODUCTION and FORCES the next tool
 # (AppendFile to drive content, FinalizeFile to seal). Empirically, completion
 # improved significantly; forcing (not wording) is the active ingredient.
 # Universal + a strict no-op for a model that produces bytes every turn.
    longfile_convergence_enabled: bool = Field(
        default=True,
        description=(
            "Master kill-switch for the runtime-driven large-file convergence "
            "driver. When False the engine NEVER detects stalls, NEVER forces "
            "AppendFile/FinalizeFile, and the truncation recovery message keeps "
            "its original discard-redo wording — i.e. behaviour is BIT-IDENTICAL "
            "to before this feature. When True the runtime drives a stalled "
            "large-file write to completion (see the ``longfile_*`` knobs below). "
            "Universal: a model that adds bytes every turn never stalls, so the "
            "driver is inert for strong models "
            "even when enabled. Tenant-overridable."
        ),
    )
    longfile_stall_turns: int = Field(
        default=2,
        gt=0,
        description=(
            "stall threshold: the number of consecutive "
            "assistant turns with NO byte-adding mutation (a Write/AppendFile "
            "that actually grew the file) while the active artifact is below "
            "its expected-complete floor (``longfile_expected_floor_bytes``) "
            "before the runtime forces the next tool. The detector keys on BYTE "
            "PRODUCTION, NOT append-count and NOT the prose path (both are "
            "bypassed by the model's 'header-then-idle-inspect' shape). Default "
            "2 allows ONE self-correction turn before forcing (gentler/more "
            "universal than the probe's aggressive K=1, which is also valid). "
            "Tenant-overridable."
        ),
    )
    longfile_max_forced_appends: int = Field(
        default=8,
        gt=0,
        description=(
            "per-run cap on forced ``tool_choice="
            "AppendFile`` rounds. Once this many forced appends have fired the "
            "runtime stops forcing appends (and may force a single FinalizeFile "
            "if the file is at/above floor). Subordinate to "
            "``max_turns_per_run`` so the convergence driver can NEVER spin. "
            "Tenant-overridable."
        ),
    )
    longfile_max_forced_finalizes: int = Field(
        default=2,
        gt=0,
        description=(
            "per-run cap on forced ``tool_choice="
            "FinalizeFile`` rounds (plateau-driven OR done-with-content-driven "
            "OR the terminal seal after enough forced appends). Bounds the seal "
            "so a model that ignores the forced finalize cannot loop. "
            "Tenant-overridable."
        ),
    )
    longfile_plateau_delta_fraction: float = Field(
        default=0.25,
        gt=0.0,
        description=(
            "byte-plateau threshold. Once the file is "
            "at/above its expected floor AND at least "
            "``longfile_plateau_min_mutations`` successful byte-adding "
            "mutations have landed, a forced FinalizeFile fires when the most "
            "recent mutation delta falls below this fraction of the "
            "running-mean delta across those mutations (the body has stopped "
            "growing). Tenant-overridable."
        ),
    )
    longfile_plateau_min_mutations: int = Field(
        default=2,
        gt=0,
        description=(
            "minimum number of successful byte-adding "
            "mutations required before the byte-plateau finalize trigger "
            "(``longfile_plateau_delta_fraction``) is allowed to fire. Prevents "
            "a single early write from being read as a plateau. "
            "Tenant-overridable."
        ),
    )
    longfile_expected_floor_bytes: int = Field(
        default=4096,
        gt=0,
        description=(
            "expected-complete byte floor. Below it the "
            "artifact is treated as INCOMPLETE so the stall detector keeps "
            "driving forced AppendFile; at/above it a forced FinalizeFile is "
            "PERMITTED (subject to the empty-finalize guard "
            "``longfile_min_finalize_fraction``). A conservative universal "
            "default of 4096 bytes (the smallest validated task floor) — a "
            "merely-truncated single header is below this, so a partial write "
            "is never mistaken for a complete file. Tenant-overridable per the "
            "deliverable sizes a tenant expects."
        ),
    )
    longfile_min_finalize_fraction: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "the HARD empty-finalize guard fraction (the "
            "validated edge). A forced FinalizeFile is NEVER issued unless "
            "``file_bytes >= max(1, longfile_expected_floor_bytes * "
            "longfile_min_finalize_fraction)``. This blocks the failure the "
            "probe exposed (forced-finalize firing on a 0-byte / below-floor "
            "file → an empty deliverable). Default 1.0 requires the file to be "
            "at/above the full floor before any forced seal; lower it (e.g. "
            "0.75) only if a tenant wants to seal slightly-under-floor files. "
            "Tenant-overridable."
        ),
    )
    longfile_tail_anchor_chars: int = Field(
        default=200,
        gt=0,
        description=(
            "number of trailing characters of the on-disk "
            "file read into the INCOMPLETE continue/recovery message as a "
            "'tail anchor' so the model knows EXACTLY where to continue (and "
            "not repeat what is already written). Tenant-overridable."
        ),
    )
    longfile_max_appends_per_path: int = Field(
        default=40,
        gt=0,
        description=(
            "per-path forced-append circuit-breaker. The "
            "per-path counter tallies ALL successful AppendFile calls (forced "
            "AND voluntary); once it reaches this value the convergence DRIVER "
            "stops FORCING appends to that path (it seals the file if it is "
            "at/above floor, else stops driving and lets the run end). It bounds "
            "the FORCED-driver contribution to the self-loop the regression "
            "exposed; it does NOT hard-reject the model's own voluntary appends "
            "at dispatch (the truncation gate removes the small-file "
            "voluntary flood at the root). Default 40 is generous but finite — a "
            "legitimate chunked large-file write needs far fewer. Tenant-overridable."
        ),
    )
    longfile_continue_message_en: str = Field(
        default=(
            "Your write to `{path}` is INCOMPLETE — the file currently holds "
            "{file_bytes} bytes ({file_lines} lines) and it is NOT finished. Do "
            "NOT stop, do NOT declare it complete, and do NOT call FinalizeFile "
            "yet. The current tail of the file is:\n---\n{tail}\n---\n"
            "Continue from EXACTLY where that tail ends by calling "
            "`AppendFile(path=\"{path}\", content=<the NEXT part of the "
            "content>)`, and finish the file. Do NOT repeat any text already "
            "written and do NOT start over with `Write`. Call "
            "`FinalizeFile(path=\"{path}\")` ONLY after the ENTIRE file has "
            "been written."
        ),
        description=(
            "English half of the INCOMPLETE continue "
            "message the convergence driver injects on a stall. States the file "
            "is INCOMPLETE with its current bytes/lines, FORBIDS "
            "stopping/declaring done, and includes the on-disk TAIL ANCHOR "
            "(``{tail}``, last ``longfile_tail_anchor_chars`` chars) so the "
            "model continues from exactly where it stopped. It does NOT "
            "state a byte target (stating a target made a weak model pad a "
            "legitimately small file); it just says 'continue and finish the "
            "file'. It NEVER says 'safe on disk' — that wording is a known "
            "failure (the model reads 'safe' as 'done' and stops producing). "
            "Placeholders: ``{path}``, "
            "``{file_bytes}``, ``{file_lines}``, ``{tail}`` (no "
            "``{expected_floor_bytes}``). Emitted with the RU half (EN first), "
            "per the multilingual rule. ``_FIELD_MAP``-only (no "
            "catalog row, matching the truncation-message precedent). "
            "Tenant-overridable."
        ),
    )
    longfile_continue_message_ru: str = Field(
        default=(
            "Ваша запись в `{path}` НЕПОЛНАЯ — сейчас файл содержит "
            "{file_bytes} байт ({file_lines} строк), поэтому он ещё НЕ "
            "дописан. НЕ останавливайтесь, НЕ объявляйте его завершённым и пока "
            "НЕ вызывайте FinalizeFile. Текущий хвост файла:\n---\n{tail}\n---\n"
            "Продолжайте РОВНО с того места, где заканчивается хвост, вызвав "
            "`AppendFile(path=\"{path}\", content=<следующая часть "
            "содержимого>)`, и допишите файл до конца. НЕ повторяйте уже "
            "записанный текст и НЕ начинайте заново с `Write`. Вызовите "
            "`FinalizeFile(path=\"{path}\")` ТОЛЬКО после того, как ВЕСЬ файл "
            "будет записан."
        ),
        description=(
            "Russian half of the INCOMPLETE continue "
            "message (twin of ``longfile_continue_message_en``; same "
            "placeholders — no ``{expected_floor_bytes}`` byte target). "
            "Emitted together with the EN half (EN first, RU second). "
            "``_FIELD_MAP``-only (no catalog row). Tenant-overridable."
        ),
    )
    llm_provider_chain_max_advances: int = Field(
        default=2,
        ge=0,
        description=(
            "How many times one run may step down its model priority list "
            "after a runtime failure. Each step discards the prefix cache built "
            "on the current provider and starts the next one cold, and every "
            "swap invalidates the reasoning payloads on earlier assistant "
            "turns, so the count is deliberately small. Only failures a "
            "different endpoint could plausibly serve advance the chain — a "
            "rate limit, a timeout, a 5xx, a bad key, an exhausted balance, a "
            "model the endpoint does not carry. A prompt that overflows the "
            "context window, a body that is too large, a malformed request and "
            "a provider's policy refusal all keep their existing recovery and "
            "never advance. 0 disables stepping entirely while still skipping "
            "disabled and plan-restricted models before the run starts."
        ),
    )

 # ----- Transient LLM error retry (429 / timeout) -----
    llm_transient_error_retry_max_attempts: int = Field(
        default=2,
        ge=0,
        description=(
            "Bounded in-place retries for a TRANSIENT upstream LLM failure — a "
            "429 rate-limit (``LLMRateLimitError``) or a request/stream timeout "
            "(``LLMTimeoutError``) — raised on the assistant stream. These "
            "classes are retryable per the error classifier, so the loop first "
            "steps down the run's model priority list (when one is configured "
            "and the advance budget is not spent), and otherwise re-opens the "
            "SAME stream up to this many times with a backoff between attempts "
            "before going terminal. That order is deliberate: a healthy sibling "
            "provider beats sleeping on a sick one. The retry streak resets "
            "after any successful assistant stream, so the bound applies per "
            "consecutive-failure streak, not per run. 0 disables in-place retry "
            "(a transient error then relies solely on the chain, and goes "
            "terminal once that is unavailable/exhausted)."
        ),
    )
    llm_transient_error_retry_backoff_base_seconds: float = Field(
        default=1.0,
        ge=0.0,
        description=(
            "Base backoff (seconds) before the FIRST transient-error retry "
            "(429 / timeout). Attempt N waits "
            "``min(base * 2 ** (N - 1), llm_transient_error_retry_backoff_max_seconds)``. "
            "A server-stated ``Retry-After`` on the classified error, when "
            "present, takes precedence but is still clamped by the max ceiling. "
            "0.0 retries immediately (no pause). Only consulted when "
            "``llm_transient_error_retry_max_attempts`` > 0."
        ),
    )
    llm_transient_error_retry_backoff_max_seconds: float = Field(
        default=8.0,
        ge=0.0,
        description=(
            "Ceiling (seconds) for a single transient-error retry backoff, "
            "bounding both the exponential term and any server-stated "
            "``Retry-After`` so worst-case added latency is "
            "``max * llm_transient_error_retry_max_attempts``. Only consulted "
            "when ``llm_transient_error_retry_max_attempts`` > 0."
        ),
    )

 # ----- One recovery budget across the retry layers -----
    recovery_budget_max_attempts: int | None = Field(
        default=None,
        ge=0,
        description=(
            "How many recoveries one stretch without a provider answer may "
            "draw, across every layer: in-place retries, provider-chain "
            "advances, re-asks after an empty round, shrinking a request the "
            "window refused, and a host's own re-drives. Each layer keeps its "
            "own bound too; this one stops them multiplying. A round that "
            "comes back with words or tool calls ends the stretch. None (the "
            "default) counts the draws without bounding them."
        ),
    )
    recovery_budget_max_seconds: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "How long, in seconds from its first draw, one recovery stretch may "
            "last before every layer stops drawing. Wall clock, so it holds "
            "across a snapshot. None (the default) is no bound."
        ),
    )
    recovery_redrive_backoff_base_seconds: float = Field(
        default=30.0,
        ge=0.0,
        description=(
            "The first wait the terminal stop's ``recoverable_after`` advises "
            "before a host re-drives a run that failed on an outage; it doubles "
            "with each re-drive already drawn in the stretch, and is never "
            "shorter than the provider's own Retry-After."
        ),
    )
    recovery_redrive_backoff_max_seconds: float = Field(
        default=600.0,
        ge=0.0,
        description="The longest wait ``recoverable_after`` advises before an outage re-drive.",
    )
    recovery_overflow_redrive_max_attempts: int = Field(
        default=2,
        ge=0,
        description=(
            "How many times in a row a host may compact and re-drive a run the "
            "context window refused, as ``recoverable_after`` advises it. An "
            "overflow that survives compaction this often is a history too "
            "large for the window, which another attempt will not change."
        ),
    )

 # ----- LLM stream liveness -----
    llm_stream_idle_timeout_seconds: float = Field(
        default=90.0,
        gt=0.0,
        description=(
            "Hard timeout (seconds) on inactivity in the upstream LLM "
            "stream. When the wall-clock gap between two consecutive "
            "ProviderDelta events exceeds this value the watchdog raises "
            "``LLMStreamIdleError`` and the loop transitions to terminal FAILED."
        ),
    )
    llm_stream_stall_threshold_seconds: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "WARN-ONLY inter-chunk stall signal (seconds). This threshold now "
            "only feeds core telemetry (``query.py::_iter_with_idle_watchdog`` "
            "warn logging); the hard abort lives at "
            "``llm_stream_idle_timeout_seconds``. Local vLLM streams chunks "
            "every ~6ms, so a 5s inter-chunk gap is almost always executor "
            "event-loop starvation, NOT a dead socket. The adapter's "
            "inter-chunk watchdog tolerates gaps up to "
            "``llm_stream_idle_timeout_seconds`` (and extends, bounded by that "
            "same cap, while the loop-lag gauge reports starvation). This is "
            "NOT a time-to-first-byte budget; initial provider silence is "
            "governed by ``llm_provider_stream_idle_timeout_seconds``. MUST be "
            "strictly less than ``llm_stream_idle_timeout_seconds`` so the "
            "warning-vs-abort distinction holds."
        ),
    )
    llm_stream_reasoning_idle_timeout_seconds: float = Field(
        default=300.0,
        gt=0.0,
        description=(
            "Reasoning-aware idle timeout. When the watchdog has observed at "
            "least one ``ProviderDeltaKind.thinking`` (reasoning/chain-of-thought) "
            "delta within the recent window, the per-iteration ``wait_for`` "
            "budget extends from ``llm_stream_idle_timeout_seconds`` to "
            "this value. Slow MoE/reasoning models can stall ~90 s during "
            "a reasoning gap without surfacing any non-reasoning delta; the "
            "legacy 90 s hard cap cancelled the stream before the model could "
            "emit visible text. Default 300 s gives slow aggregators headroom "
            "while still bounding the worst case. "
            "It is also the budget before the first non-heartbeat delta of a "
            "request that asked for thinking, because a provider that does not "
            "stream its reasoning spends the whole think in that silence. "
            "MUST be ``>= llm_stream_idle_timeout_seconds``."
        ),
    )

 # ----- Continue-prompt fallback -----
    max_consecutive_empty_responses: int = Field(
        default=3,
        ge=0,
        description=(
            "Max consecutive assistant turns with empty content AND "
            "populated ``reasoning_content`` before terminal FAILED. "
            "Each round synthesises a continuation prompt "
            "(``continue_prompt_text``) and re-streams. The 'thinking-tokens "
            "trap' fix: small reasoning models occasionally burn their token "
            "budget on chain-of-thought and emit no visible content. Injecting "
            "a continue-nudge forces them to commit. Set to ``0`` to disable "
            "recovery."
        ),
    )
    continue_prompt_text: str = Field(
        default="Please continue.",
        description=(
            "Synthetic user-role text appended to history when the "
            "assistant turn ends with empty content + populated "
            "reasoning_content. Tenant-configurable so multilingual "
            "deployments can tune the nudge per locale."
        ),
    )
    reasoning_length_cut_retries: int = Field(
        default=2,
        ge=0,
        description=(
            "Maximum recovery retries when a length-limited response contains "
            "reasoning but no visible text or tool call. Recovery first lowers "
            "reasoning effort and then disables thinking when permitted."
        ),
    )
    reasoning_length_cut_nudge_text: str = Field(
        default=(
            "Your previous response reached the output token limit while still "
            "reasoning, before it produced an answer or a tool call, so it was "
            "discarded. Respond more concisely: think briefly, then give the "
            "answer or exactly one tool call."
        ),
        description=(
            "Synthetic user-role instruction appended on the first "
            "reasoning-only length-cut recovery attempt."
        ),
    )
    reasoning_length_cut_disable_thinking: bool = Field(
        default=True,
        description=(
            "Allow reasoning-only length-cut recovery to disable thinking "
            "after lowering reasoning effort. Deep mode remains unchanged."
        ),
    )
    reasoning_only_stream_cut_ratio: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description=(
            "Stop reading a model message once it has streamed "
            "floor(ratio x the request's max_tokens) reasoning tokens with no "
            "answer text and no tool call and goes on reasoning, and recover "
            "it as a reasoning-only length cut there instead of at the output "
            "cap. The reasoning that reaches the limit is read into the "
            "message; the stream stops at the next reasoning delta, so an "
            "answer or a tool call that follows it is read as usual, as is "
            "one that begins in the same provider chunk as a reasoning delta "
            "(ProviderDelta.answer_follows). The tokens are the run's own "
            "character-based estimate of the reasoning text, "
            "not the provider's count; it can differ from the provider's by "
            "20-30 % either way depending on the language of the reasoning, "
            "so the same ratio cuts Russian or CJK reasoning at a different "
            "real length than English. The provider request is closed and "
            "the round is retried with the next control change of the "
            "reasoning-only recovery (``reasoning_length_cut_retries``, "
            "``reasoning_length_cut_disable_thinking``): effort lowered, then "
            "thinking off. Unlike a cut at the output cap, no "
            "``reasoning_length_cut_nudge_text`` is appended, because the "
            "message did not reach its limit, and a cut at the cap later in "
            "the same message gets none either: the nudge goes only with a "
            "first retry made at the cap. A message is only watched when "
            "that recovery would retry it: thinking is on for the request, "
            "the run is not in deep mode, it is not forcing its terminal "
            "call, a retry is left and it has a control to change. Once any "
            "answer text or tool call has started the message is read to its "
            "end, however long it reasoned. A ratio whose limit is a handful "
            "of tokens cuts nearly every reasoning message at its second "
            "reasoning delta; a limit below one token watches nothing. 0 "
            "(the default) reads every message to its end."
        ),
    )

 # ----- Death-spiral guard -----
    skip_terminal_hooks_on_llm_error: bool = Field(
        default=True,
        description=(
            "Death-spiral guard — when ``True`` (the default) the engine "
            "SKIPS Stop / SessionEnd hooks on terminal cause "
            "``llm_provider_error`` (any of LLMProviderError, "
            "LLMStreamIdleError, post-retry LLMContextWindowExceeded, "
            "MaxOutputTokensExhausted). Prevents broken-provider runs from "
            "cascading through error-only hooks. Set to ``False`` for "
            "diagnostic deployments where Stop hooks SHOULD see the LLM error "
            "(e.g. error-classifier hooks)."
        ),
    )

 # ----- Finalization gate -----
    finalization_gate_enabled: bool = Field(
        default=False,
        description=(
            "Kill-switch for the finalization gate. "
            "When True, the executor invokes ``verify_declared_deliverables`` "
            "+ ``decide_finalization`` during ``_finalise_run``, AND passes the "
            "model-facing ``<finalization_contract>`` JSON TEMPLATE block "
            "(``build_finalization_contract_block``) into the leader system "
            "prompt. The gate's verdict (``completed`` / ``partial`` / "
            "``failed`` / ``unknown``) SUPERSEDES the tool-errors-count "
            "downgrade when ``declared_deliverables`` is non-empty. "
            "Default is False: the prose ``<finalization_contract>`` template "
            "made models declare deliverables then ``end_turn`` WITHOUT calling "
            "Write and leaked the raw XML into the chat as plain text. With "
            "the default off the contract block "
            "is no longer injected and the gate short-circuits to ``None`` so "
            "terminal completed/partial classification falls back to the "
            "tool-errors heuristic — which works normally WITHOUT any contract "
            "(``verify_declared_deliverables`` returns ``None``, "
            "``apply_finalization_decision`` passes ``terminal_status`` "
            "through, ``build_finalization_contract_event_for_run`` emits no "
            "event). The typed ``Finalize`` tool "
            "(``agent_finalize_tool_as_terminal``) remains the opt-in "
            "replacement. Set True per-tenant via the Constants page to "
            "restore the gate + the prose template block."
        ),
    )

 # ----- DAG tool-precondition mechanism --------
    tool_preconditions_enabled: bool = Field(
        default=False,
        description=(
            "Enforce :attr:`ToolDefinition.preconditions` at dispatch time. "
            "When True, a tool call whose preconditions are not satisfied "
            "returns a ``[PRECONDITION NOT MET: ...]`` error envelope instead "
            "of dispatching. Ported from the v1 DAG Precondition pattern "
            "(commit ``7dfa1ff``: ``protocore.runtime.tool_preconditions``). "
            "The mechanism is the foundation for "
            "the ``AppendFile`` / ``FinalizeFile`` workflow shipped in the "
            "same batch — ``FinalizeFile`` requires a prior ``AppendFile`` "
            "for the same path before the file can be marked complete. Set "
            "False to disable enforcement (precondition lists are ignored "
            "and every tool call dispatches without the pre-flight check). "
            "Default is False: the only live precondition observed in production "
            "was a false-positive (model called ``FinalizeFile`` after ``Write``, "
            "blocked by ``AppendFile:{path}`` precondition). Mechanism stays wired "
            "but inert until the ``file_path`` vs ``path`` alias resolution lands "
            "in ``resolve_precondition``."
        ),
    )

 # ----- Adaptive safety band -----
    adaptive_safety_band_enabled: bool = Field(
        default=True,
        description=(
            "Kill-switch for the AdaptiveSafetyBand. "
            "When True (default), the LLM output budget is reduced by the "
            "calibrated band so the prompt + max_tokens stay under the "
            "provider context window. Set False to roll back to a static "
            "safety margin (effectively band=0)."
        ),
    )

 # ----- Approval-gate kill-switch -----
    approval_gate_web_enabled: bool = Field(
        default=False,
        description=(
            "If False, require_approval outcomes from PreToolUse hooks are "
            "downgraded to allow for runs originating from chat/web mode. "
            "Sandbox isolation + dangerous_commands.py deny patterns are the "
            "production safety boundary in web mode. Set TRUE only for future "
            "CLI runs where local FS access makes approval meaningful."
        ),
    )

 # ----- Universal terminal-tool nudge -----
 #
 # Any tenant can declare a terminal tool name via
 # ``leader_config.expected_terminal_tool``; when set AND
 # ``terminal_tool_nudge_enabled`` is True the query loop emits a single
 # contract-repair nudge if a run is about to finish without that tool's
 # successful terminal result in history. Defaults to False so tenants
 # that never declared a terminal tool keep their snapshot semantics.
    terminal_tool_nudge_enabled: bool = Field(
        default=False,
        description=(
            "When True AND ``QueryEngineConfig.expected_terminal_tool`` is "
            "non-empty, a run that ends a turn without a successful terminal "
            "tool result is made to call it. A turn that ended with a "
            "substantive answer is followed by forced requests (see "
            "``terminal_tool_forced_max_attempts``) that append nothing to "
            "the transcript. A turn that ended with no answer gets one "
            "additional user message from the ``terminal_tool_nudge`` prompt "
            "template asking for the answer and the call, and the answer it "
            "then writes is forced. The model still chooses the tool "
            "arguments."
        ),
    )
    preserve_completed_answer_on_stream_error: bool = Field(
        default=True,
        description=(
            "When True, a transient LLM provider / idle-stream error raised on a "
            "harness-forced continuation turn (the terminal-tool nudge or a "
            "continue-prompt injection) does NOT drive the run terminal FAILED "
            "if a substantive user-facing assistant answer was already produced "
            "in a prior turn. Instead the run completes on that already-delivered "
            "answer. Closes the false-negative where a complete reply streamed, "
            "the model never called the terminal tool, the forced finalize-nudge "
            "turn then hit a transient upstream error, and the run was mislabeled "
            "failed even though the user's answer was intact. The substantive "
            "floor reuses ``finalize_prose_gate_min_chars``. Set False to restore "
            "the prior behaviour where any provider error on the continuation "
            "propagates as the run's terminal status."
        ),
    )
    empty_completion_guard_enabled: bool = Field(
        default=True,
        description=(
            "When True, an assistant turn that ends with ``finish_reason='stop'`` "
            "and NO visible text, NO tool calls and NO reasoning_content is NOT "
            "sealed as a silent empty COMPLETED when the run has not yet produced "
            "any visible assistant answer and no terminal tool result is in "
            "history. Instead the loop grants a bounded re-drive "
            "(``empty_completion_guard_max_redrives``) to give the model another "
            "chance to answer, and — once that budget is exhausted — terminates "
            "the run FAILED with a ``no_answer_empty_completion`` reason rather "
            "than reporting an empty turn as a clean answer. Runs a turn that "
            "already delivered a substantive answer, or one whose current turn "
            "carried text/tools/reasoning, are unaffected (they complete "
            "normally). Set False to restore the prior behaviour where a bare "
            "empty end_turn seals COMPLETED with no answer."
        ),
    )
    empty_completion_guard_max_redrives: int = Field(
        default=1,
        ge=0,
        description=(
            "Number of bounded re-drives the empty-completion guard grants when "
            "a turn ends empty with no answer yet in history. Each re-drive "
            "injects an API-valid synthetic assistant+user continue pair and "
            "re-opens the stream once. Exhausting the budget routes to a FAILED "
            "terminal instead of a silent empty COMPLETED. 0 skips the re-drive "
            "and goes straight to the FAILED terminal on the first bare-empty "
            "completion. Only consulted when ``empty_completion_guard_enabled``."
        ),
    )
    terminal_tool_nudge_write_first_enabled: bool = Field(
        default=True,
        description=(
            "Extends the terminal-tool nudge: when the nudge fires AND no "
            "successful file-write tool result "
            "(``terminal_tool_nudge_file_write_tool_names``) is in history, "
            "the nudge text is prefixed with the "
            "``terminal_tool_nudge_write_first`` prompt template so the model "
            "is steered to call the actual deliverable write tool first, not "
            "just the terminal tool. The nudge fires only for a turn that "
            "ended with no answer; a turn that ended with prose is sealed by "
            "a forced terminal call instead, so prose that merely announces a "
            "file ('Now let me write this file') is not steered by this "
            "prefix unless ``terminal_tool_nudge_write_first_before_forcing`` "
            "is on. Bounded by the single-shot nudge latch (never loops)."
        ),
    )
    terminal_tool_nudge_file_write_tool_names: tuple[str, ...] = Field(
        default=("Write", "AppendFile"),
        description=(
            "Tool names that count as a file-write deliverable for the "
            "``terminal_tool_nudge_write_first_enabled`` history check. When "
            "the terminal nudge fires and NONE of these tools has a "
            "successful (non-error) result in history, the write-first "
            "prefix is added. Configurable so a tenant with differently "
            "named write tools stays universal — no the host tool name is "
            "hardcoded in core."
        ),
    )
    terminal_tool_forced_max_attempts: int = Field(
        default=3,
        ge=0,
        description=(
            "Budget for forcing the terminal call once a run's answer is "
            "delivered. When a turn ends with a substantive visible answer and "
            "no terminal tool result while ``terminal_tool_nudge_enabled`` is "
            "on, every further request is constrained to a tool call and "
            "nothing is appended to the transcript: each names the terminal "
            "tool in the provider's native ``tool_choice``, except that the one "
            "following the run's first terminal-tool refusal marked with "
            "``TERMINAL_REFUSAL_NEEDS_WORK_METADATA_KEY`` requires any tool "
            "call, so the model can do the missing work; other refusals are "
            "forced again by name. Each forced request spends one; so does "
            "each time the forcing steps aside for a gate's corrective or a "
            "message for the model (stepping aside because the model resumed "
            "work does not spend again). Once it is spent the run completes "
            "on the answer it delivered. 0 completes on the delivered answer "
            "without forcing."
        ),
    )
    terminal_tool_nudge_write_first_before_forcing: bool = Field(
        default=False,
        description=(
            "Let the write-first nudge come before a forced terminal call. When "
            "True, a turn that ends with prose while the run has written "
            "nothing with any of ``terminal_tool_nudge_file_write_tool_names`` "
            "(and has at least one of those tools) first gets the one-time "
            "nudge with the ``terminal_tool_nudge_write_first`` prefix, as if "
            "no answer had been given; the answer the model ends on after it "
            "is then sealed by force. For hosts whose models tend to announce "
            "a file and stop. The cost is the nudge's: the request after it is "
            "free, so a model that had in fact answered may answer again. "
            "Default False: the prose is sealed at once."
        ),
    )
    terminal_tool_forced_thinking_enabled: bool = Field(
        default=False,
        description=(
            "Whether native thinking stays on for forced terminal-tool "
            "requests. Off by default: such a request can only produce tool "
            "calls, and a thinking model given a forced tool choice was "
            "measured to spend its whole output budget reasoning before the "
            "constrained call begins, ending length-cut with no call, while "
            "the same request with thinking off returned the call every time "
            "in about a second. For a terminal tool whose arguments carry the "
            "answer text, off also means those arguments are written without "
            "thinking. Some providers reject a forced tool choice combined "
            "with extended thinking outright, so turning this on can fail the "
            "forced request there."
        ),
    )

 # ----- Universal prose-gate before a background terminal -----
 # terminal tool. The terminal tool (e.g. ``Finalize``) is being made a
 # pure background gate: its ``answer`` field is removed and its tool_use /
 # tool_result pair is filtered from the stream + durable history, so the
 # user-facing answer MUST be the model's own visible prose. Empirically a
 # small tail of runs call the terminal tool with NO substantive prose after
 # their last real work; for those the runtime injects ONE bounded repair
 # turn instructing the model to write the answer as normal text first, then
 # call the terminal tool, and re-drives once. One-shot per run, snapshot-
 # persisted. Universal — keyed only on ``expected_terminal_tool`` + the
 # visible-prose history predicate; no per-model / per-tool hard-coding.
    finalize_prose_gate_enabled: bool = Field(
        default=True,
        description=(
            "when True AND "
            "``QueryEngineConfig.expected_terminal_tool`` is set AND the run is "
            "about to latch that terminal tool's result while it has produced "
            "NO substantive visible assistant prose after its latest "
            "non-terminal (real work) tool, the runtime VETOES the terminal "
            "dispatch ONCE and injects one bounded repair turn (rendered from the "
            "``finalize_prose_gate_repair`` prompt template) asking the model to emit the "
            "final answer as normal assistant text and THEN call the terminal "
            "tool. The terminal tool is made a background gate (its tool_use / "
            "tool_result pair is filtered from the stream + durable history and "
            "its answer field is dropped), so the user-facing answer must be "
            "the model's prose; this gate guarantees it exists. One-shot per "
            "run (``_finalize_prose_gate_used`` latch, snapshot-persisted) so a "
            "second prose-less terminal after the repair finalises rather than "
            "looping. Universal: keyed only on the per-tenant terminal-tool "
            "contract, never a specific tool name or model. The SAME floor, "
            "latch and repair text also apply at the PLAIN-STOP completion — a "
            "run the model ends with ``finish_reason='stop'`` and no tool call, "
            "which is how a deployment that declares no terminal tool ends "
            "nearly every run and therefore the only path on which the "
            "dispatch-seam veto above can never participate. Because the two "
            "paths share one latch the SHORT-ANSWER test fires at most once per "
            "run in total; the POINTER test rides the same two seams and the "
            "same kill switch but carries its own, larger bound "
            "(``finalize_prose_gate_pointer_max_repair_attempts``), so spending "
            "one no longer silences the other. Set False to restore the prior "
            "behaviour on BOTH paths and BOTH tests (a "
            "payload-only terminal finalises immediately, and a run that stops "
            "with a below-floor answer completes as-is)."
        ),
    )
    finalize_prose_gate_min_chars: int = Field(
        default=1,
        ge=0,
        description=(
            "minimum length (in characters, stripped) a "
            "visible assistant prose block must reach to count as a substantive "
            "user-facing answer for the ``finalize_prose_gate_enabled`` check. "
            "Prose shorter than this floor that appears after the latest real "
            "work tool does NOT satisfy the gate, so the repair turn still "
            "fires. Default 1 = 'any non-empty visible prose after the last work "
            "tool IS the answer' — a terse-but-complete reply (e.g. ``144``, "
            "``Привет``, ``Запомнил: …``) counts and is NOT re-emitted or "
            "veto'd. Deliberately DECOUPLED from "
            "``finalization_empty_contract_min_response_chars`` (the "
            "analytic-contract empty-prose floor, default 100): a 100-char floor "
            "here mis-classified short valid answers as 'no prose', driving the "
            "duplicate re-emit + the bilingual fallback. The genuinely "
            "empty ``Finalize`` tail still has 0 prose, so the gate (and the "
            "the host net, which uses an independent floor of 1) still "
            "protect it. Set to 0 to also accept the empty string (degenerate)."
        ),
    )

 # ----- The narration a delegating leader opens its answer with -----
 #
 # A leader that farmed work out to subagents opens its reply by reporting its
 # own progress — "Now I have all the material. Let me compile the review." —
 # and only then answers. It is not a prompt failure that more prompting fixes:
 # the instruction not to do it has been stated, rendered on every call and
 # measured as ignored. The narration and the answer are one text block by
 # construction (the terminal tool carries no answer field, so the reply is
 # prose), so the only thing left to act on is the block, and the action is to
 # split it and mark the first half collapsed. Nothing is deleted.
    delegated_answer_narration_split_enabled: bool = Field(
        default=True,
        description=(
            "When True, an assistant text block produced by a run that has "
            "DELEGATED at least one subtask is split where it opens with "
            "process narration: the leading narration becomes its own "
            "``collapsed`` content block and the answer continues in a "
            "``public`` one. The mark is carried per block, so the live stream "
            "and the durable transcript render the same thing. Only ever "
            "COLLAPSES — no text is removed from the answer on any path, and a "
            "misfire costs a leading sentence rendered as a chip. Gated on "
            "delegation because that is where the behaviour was measured: "
            "without it a minority of answers open this way, with it almost "
            "every one does, and a run that dispatched no subtask is left "
            "untouched. This is the only place in the runtime where a "
            "reader-facing visibility decision reads the TEXT rather than the "
            "structure of the turn, which is why it has a switch: a lexical "
            "rule fails per language and per phrasing, and to an operator the "
            "failure looks like an answer that lost its first sentence with "
            "nothing in the transcript to connect it to this code. Set False "
            "to leave every text block whole."
        ),
    )
    delegated_answer_narration_scan_chars: int = Field(
        default=600,
        ge=0,
        description=(
            "How far into a text block "
            "``delegated_answer_narration_split_enabled`` may look for leading "
            "narration. The scan also stops at the first paragraph break and "
            "at the first sentence that is not narration, so this is a "
            "ceiling rather than the usual bound — measured openers run to "
            "about 170 characters. It caps the cut point: no split can ever "
            "collapse more than this many characters, whatever the text says. "
            "0 disables the scan (equivalent to the toggle being off)."
        ),
    )
    delegated_answer_narration_min_answer_chars: int = Field(
        default=200,
        ge=0,
        description=(
            "How much answer must survive AFTER the collapsed narration for "
            "``delegated_answer_narration_split_enabled`` to split at all. A "
            "reply that is narration and little else stays whole and visible: "
            "collapsing it would leave the reader an empty bubble, which is "
            "worse than the narration. On the live stream this is also what "
            "the split waits to observe before it commits, so the decision is "
            "never made on a block that turns out to be short. 0 removes the "
            "floor (a block that is entirely narration would then collapse "
            "entirely — degenerate)."
        ),
    )

 # ----- Whether the user can reach the agent's workspace -----
 #
 # A product fact about the surface a run is serving, not a switch for any one
 # mechanism: it says whether the person reading the reply can open the files
 # the agent wrote. A dashboard / IDE surface with a file browser may
 # legitimately be answered with a path; a chat window may not, and there
 # "saved to workspace/report.md" is an empty reply however many characters of
 # filing notice surround it.
    workspace_visible_to_user: bool = Field(
        default=True,
        description=(
            "Whether the user reading a run's reply can browse the agent's "
            "workspace and open the files it wrote. True (the default) is the "
            "surface with a file browser: pointing the user at a written file IS "
            "a complete answer there, so nothing about the answer floor changes. "
            "Set False for a chat-only surface, where the reply is the only "
            "thing the user ever sees: the substantive-answer floor then "
            "additionally treats a reply that is principally a POINTER to a file "
            "this run wrote — it names the file and is a small fraction of what "
            "was written into it — as no answer at all, and spends the gate's "
            "single repair turn asking for the substance in the reply itself. "
            "Tuned by ``finalize_prose_gate_pointer_max_answer_fraction`` and "
            "``finalize_prose_gate_pointer_min_written_chars``. The file is "
            "still written either way: this refuses the ANSWER, never the write."
        ),
    )
    finalize_prose_gate_pointer_max_answer_fraction: float = Field(
        default=0.2,
        ge=0.0,
        description=(
            "How small a reply must be, RELATIVE to the content this run wrote "
            "into the file the reply names, before it counts as principally a "
            "pointer rather than an answer. A reply reaching this fraction of "
            "the written content stands as written. Only consulted when "
            "``workspace_visible_to_user`` is False. Default 0.2 — a fifth of "
            "the document — sits above the filing notices measured in "
            "production (a 13 KB article reported back as 1.2-1.9 KB of 'saved "
            "to <path> … structure: 1. Введение …' is 0.09-0.15 of what was "
            "written) and below a reply that carries the substance back. The "
            "demand scales with the deliverable and is deliberately not capped: "
            "a reply that is a twentieth of a 40 KB report is a pointer to a "
            "document the user cannot open, whatever its absolute length. Lower "
            "it to demand less; 0.0 disables the pointer test outright, leaving "
            "the plain length floor."
        ),
    )
    finalize_prose_gate_pointer_min_written_chars: int = Field(
        default=4_000,
        ge=0,
        description=(
            "How much content this run must have written into a SINGLE file "
            "before a reply that merely points at it can be refused — characters "
            "of the write tool's content argument, accumulated per target path "
            "across the run's successful writes. Only consulted when "
            "``workspace_visible_to_user`` is False. Default 4000, roughly 600 "
            "words, is the line between a deliverable and everything a run "
            "legitimately writes in passing: a scratch file, a config, a patch, "
            "a to-do list, a chunk of code. Below it the pointer test never "
            "fires however terse the reply, which bounds the cost of being wrong "
            "to runs that really did produce a document. With the default "
            "fraction the smallest reply this can ever ask for is 800 "
            "characters. Raise it to narrow the mechanism to large "
            "deliverables; 0 disables the pointer test outright."
        ),
    )
    finalize_prose_gate_pointer_max_repair_attempts: int = Field(
        default=1,
        ge=0,
        description=(
            "How many repair turns the POINTER refusal may spend on one run "
            "before it gives up and lets the run finish with whatever answer it "
            "has. Its own budget, deliberately not the substantive-answer "
            "floor's single shot: the two catch different failures.\n\n"
            "Default 1 because three was measured WORSE than one. The reasoning "
            "for a larger budget was sound and wrong: the pointer test detects "
            "its failure perfectly, a single repair turn was seen to change "
            "nothing, and the neighbouring read-back driver does show second "
            "attempts landing work the first did not — so three looked like the "
            "obvious bound. Measured on the same code and configuration with "
            "only this value changed, the article scenario produced an "
            "acceptable answer in 2 of 3 runs at one attempt and 0 of 3 at "
            "three. The mechanism is plausible: every attempt spends one of the "
            "run's turns and grows the context the answer is written from, so "
            "extra asking can push a run past its ceiling before it writes the "
            "real answer — the repair costs turns and the asking itself buys "
            "nothing, because a request repeated does not become a compulsion. "
            "Raise it only against fresh evidence for a particular deployment; "
            "an unbounded retry turns a run that delivered a filing notice into "
            "a run that delivers nothing at all. Every INJECTED repair turn charges one "
            "attempt, whether or not the reply improved (see "
            "``_charge_pointer_answer_repair``). Snapshot-persisted, so a "
            "cross-pod resume cannot hand a run a fresh budget. Set to 1 for the "
            "single-shot behaviour the substantive-answer floor has; 0 disables "
            "the pointer refusal outright while leaving the length floor and "
            "``workspace_visible_to_user``'s other effects alone."
        ),
    )

 # ----- External trial-deadline early finalize -----
 #
 # When a run executes under an external wall-clock deadline (e.g. an
 # eval harness that reaps the run), submitting the terminal tool after
 # the deadline scores as "no answer provided". When ``agent_max_seconds``
 # is set, the query loop fires the SAME latched terminal-tool nudge that
 # the voluntary-finish/backstop paths use,
 # ``agent_deadline_finalize_slack_seconds`` BEFORE the budget runs out —
 # forcing an early best-effort finalize (emit the terminal tool with
 # whatever durable answer exists) while the run is still live. Universal:
 # keyed off ``expected_terminal_tool`` + these RCs, no per-tenant
 # hardcoding. The latch fires at most once per run (shares the loop's
 # terminal-nudge latch). Default 0.0 disables the budget entirely.
    agent_max_seconds: float = Field(
        default=0.0,
        ge=0.0,
        json_schema_extra={"zero_means_unlimited": True},
        description=(
            "Wall-clock budget (seconds) for a single run. "
            "When > 0 AND ``expected_terminal_tool`` is set AND no terminal "
            "result is in history yet, the query loop forces an early "
            "best-effort finalize (terminal-tool nudge + terminal-only "
            "latch) once the run has been live for "
            "``agent_max_seconds - agent_deadline_finalize_slack_seconds``, "
            "so the model submits its answer BEFORE an external trial / "
            "reaper kills the run. Measured from ``QueryEngine.run`` entry "
            "via a monotonic clock, persisted across resume so a re-driven "
            "run keeps one budget. Default 0.0 disables it (reproduces "
            "today). This is contract-repair finalization, not scorer "
            "automation: the model still chooses the answer."
        ),
    )
    agent_deadline_finalize_slack_seconds: float = Field(
        default=45.0,
        ge=0.0,
        description=(
            "Headroom (seconds) subtracted from "
            "``agent_max_seconds`` to decide when the early-finalize nudge "
            "fires. Must leave enough time for one terminal-tool round-trip "
            "(+ its own ``terminal_tool_answer_timeout_retry_attempts``) "
            "before the external reaper. Inert when ``agent_max_seconds`` "
            "is 0.0."
        ),
    )

 # ----- Pre-terminal self-verify turn -----
 #
 # Before committing a terminal answer, optionally inject ONE bounded,
 # latched corrective turn when an host-supplied trigger detects a
 # problem (e.g. a cited path absent from observed runtime state, or a
 # declared mutation that never landed). The TRIGGER lives in the host;
 # core owns only the latch + the bounded single-turn injection.
 # Default False → no extra turn → bit-identical to prior behaviour.
    pre_terminal_self_verify_enabled: bool = Field(
        default=False,
        description=(
            "Kill-switch for the pre-terminal self-verify turn. When True AND "
            "an host-supplied "
            "``QueryEngineConfig.pre_terminal_self_verify_trigger`` returns "
            "a corrective message at the moment a terminal-tool result would "
            "be committed, the query loop instead injects ONE corrective "
            "user turn and lets the model run one more bounded turn before "
            "finalising. Fires at most once per run (latched). Default "
            "False (no extra turn). Universal: the trigger predicate is "
            "tenant-supplied; core never hardcodes domain-specific logic."
        ),
    )
    pre_terminal_self_verify_max_extra_turns: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum number of corrective self-verify turns the loop may "
            "inject per run. The latch already bounds this to one fire; "
            "this cap is an additional explicit ceiling so a "
            "future multi-fire variant stays bounded. 0 disables the "
            "injection even when ``pre_terminal_self_verify_enabled`` is "
            "True. Shared budget: the PRE-DISPATCH terminal-tool verify seam "
            "(``pre_dispatch_terminal_verify_enabled``) debits the SAME "
            "per-run counter, so the total number of corrective turns a run "
            "may receive from either self-verify seam is bounded by this one "
            "ceiling."
        ),
    )

 # ----- PRE-DISPATCH terminal-tool verify -----
 #
 # The ``pre_terminal_self_verify_*`` seam above runs AFTER the loop
 # has already dispatched the terminal tool. For a terminal tool whose
 # side effect (an external answer-submission RPC) fires inside its own
 # ``run``, a post-dispatch corrective turn is POST-SUBMIT — it cannot
 # repair a fabricated ref or a declared-but-missing mutation because the
 # scorer already saw the answer. This gate adds a PRE-DISPATCH validation
 # seam: an host-supplied ``QueryEngineConfig.pre_dispatch_terminal_
 # verify_trigger`` is consulted in ``_dispatch_tool`` BEFORE the dispatcher
 # runs the terminal tool. If it returns a corrective message, the loop
 # VETOES the terminal dispatch (no RPC fires), injects ONE bounded
 # corrective user turn, and re-drives so the model can fix the answer
 # before re-submitting. Fires at most once per run (durable latch) and
 # shares the ``pre_terminal_self_verify_max_extra_turns`` ceiling. Default
 # False → no veto → bit-identical to prior behaviour. Universal: the
 # predicate is tenant-supplied (it inspects the un-submitted ``ToolCall``
 # arguments + caller-provided observed state); core never hardcodes
 # domain-specific logic.
    pre_dispatch_terminal_verify_enabled: bool = Field(
        default=False,
        description=(
            "Kill-switch for the PRE-DISPATCH "
            "terminal-tool verify seam. When True AND the tool about to be "
            "dispatched is the configured ``expected_terminal_tool`` AND an "
            "host-supplied "
            "``QueryEngineConfig.pre_dispatch_terminal_verify_trigger`` "
            "returns a corrective message for that un-submitted tool call, "
            "the query loop VETOES the terminal dispatch (the tool's "
            "external side effect never fires), injects ONE corrective user "
            "turn, and re-drives one more bounded turn so the model can "
            "repair the answer BEFORE re-submitting. Fires at most once per "
            "run (durable latch persisted across resume) and debits the "
            "shared ``pre_terminal_self_verify_max_extra_turns`` budget. "
            "Default False reproduces prior behaviour (no veto). Universal: the "
            "predicate is tenant-supplied; core never hardcodes "
            "domain-specific logic. This is contract-repair, not scorer automation — the "
            "model still chooses the corrected answer."
        ),
    )

 # ----- Parallel read-dispatch gate -----
 #
 # The parallel read fast path fans concurrent-safe read tools out under
 # ``asyncio.gather`` (``query.py`` ~1278-1527). These knobs let an
 # operator (a) disable the fan-out entirely (rollback to serial
 # dispatch) and (b) bound the per-batch fan-out so a turn that emits
 # many parallel reads chunks into ≤N-wide gather batches. Bounding the
 # fan-out matters when read handlers append to shared observed state
 # (which they must guard with the engine's shared-state lock — see
 # ``QueryEngine`` — before enabling this for a state-mutating tenant, else a
 # "correct refs zeroed" race can
 # reappear). Defaults reproduce prior behaviour: enabled, generous cap.
    parallel_read_tools_enabled: bool = Field(
        default=True,
        description=(
            "Kill-switch for the parallel read-tool "
            "fast path. When True (default), adjacent "
            "concurrent-safe, non-destructive, non-hook-gated tool calls in "
            "one assistant turn fan out under ``asyncio.gather``. Set False "
            "to dispatch every tool serially (rollback). Behaviour is "
            "otherwise identical; the deterministic transcript-order replay "
            "(snapshot/restore/replay helpers) is preserved either way."
        ),
    )
    parallel_read_tools_max_fanout: int = Field(
        default=0,
        ge=0,
        json_schema_extra={"zero_means_unlimited": True},
        description=(
            "Maximum number of tool calls dispatched in a "
            "single ``asyncio.gather`` batch. ``0`` (default) means "
            "UNLIMITED — every adjacent parallel-eligible run fans out in a "
            "single unbounded gather. A value ``> 0`` chunks a longer "
            "parallel-eligible run into ≤N-wide sub-batches (each going "
            "through the same snapshot→gather→restore→replay sequence, "
            "preserving LLM-requested order) to bound concurrent load on a "
            "backend that degrades under contention; tenants set a finite "
            "cap via a per-tenant override. Inert when "
            "``parallel_read_tools_enabled`` is False. The default ``0`` is "
            "the value-preserving sentinel: it reproduces unbounded fan-out "
            "for every tenant that does not set an explicit cap."
        ),
    )
    parallel_subagents_enabled: bool = Field(
        default=True,
        description=(
            "Master switch for concurrent subagent delegation. When True "
            "(default), if the assistant emits two or more adjacent Agent "
            "(subagent-dispatch) calls in a single turn, those calls run "
            "concurrently under a bounded semaphore instead of strictly one "
            "after another; the leader still blocks until the whole group "
            "finishes and each tool result is recorded in the order the "
            "assistant requested it. Set False to dispatch every delegation "
            "call serially (rollback). Non-delegation tools are unaffected."
        ),
    )
    max_concurrent_subagents: int = Field(
        default=4,
        ge=1,
        le=64,
        description=(
            "Maximum number of delegated subagents that run concurrently "
            "within one leader assistant turn. When the assistant emits more "
            "adjacent Agent calls than this cap, the excess run in waves as "
            "slots free up. 1 makes delegation effectively sequential "
            "(behaviour identical to the serial path). Only takes effect when "
            "parallel_subagents_enabled is True. Raise to widen fan-out at the "
            "cost of more concurrent child runs (each consumes tokens and a "
            "sandbox slot)."
        ),
    )
    max_concurrent_subagents_per_tree: int = Field(
        default=8,
        ge=0,
        description=(
            "Maximum number of parallel-group-dispatched subagent runs that "
            "execute concurrently across the WHOLE run tree (the additive sum "
            "over every nested delegation group, not just one leader turn). "
            "``max_concurrent_subagents`` still bounds the WIDTH of each "
            "individual group; this bounds their SUM so nested delegation across "
            "depth cannot compound multiplicatively (depth x width) and overrun "
            "the shared sandbox / token budget. Enforced deadlock-free by "
            "releasing a run's tree slot while it awaits its own children and "
            "reacquiring it afterwards, so a blocked parent never pins a slot its "
            "descendants need. ``0`` (the value-preserving sentinel, consistent "
            "with parallel_read_tools_max_fanout) means UNLIMITED — the tree cap "
            "is inert and only the per-group width caps apply, reproducing the "
            "pre-cap multiplicative behaviour. Only takes effect when "
            "parallel_subagents_enabled is True. The value is captured when a "
            "tree's budget is first minted (at its first parallel fan-out); an "
            "in-flight tree does not converge to a mid-flight edit — new trees "
            "pick up the change."
        ),
    )
    max_subagent_runs_per_tree: int = Field(
        default=24,
        ge=0,
        description=(
            "CUMULATIVE cap on how many delegated child runs one root run may "
            "START over its whole lifetime, counted across every descendant at "
            "every depth and never reset between waves. The concurrency caps "
            "(max_concurrent_subagents, max_concurrent_subagents_per_tree) and "
            "the depth cap (max_subagent_depth) are all INSTANTANEOUS: a leader "
            "that dispatches a legal-width group, waits for it and dispatches "
            "another passes every one of them on every wave, so before this "
            "constant existed the total number of child runs was bounded only by "
            "wall-clock. When the cap is reached, further delegation calls are "
            "refused with an explicit tool result telling the leader the budget "
            "is spent and to finalize on what it has; children already running "
            "are left alone and the run can still write its answer. ``0`` means "
            "UNLIMITED (the pre-cap behaviour), consistent with the sentinel on "
            "max_concurrent_subagents_per_tree. The default of 24 is a judgement "
            "and not a measurement: it is six full waves at the default fan-out "
            "of 4, comfortably above any delegation pattern seen in normal use "
            "and below the runaway that motivated the bound. Per-tenant "
            "overridable, and narrowable further by an access plan. Captured "
            "when the run's ledger is minted; an in-flight run does not converge "
            "to a mid-flight edit."
        ),
    )
    max_total_tokens_per_tree: int = Field(
        default=20_000_000,
        ge=0,
        description=(
            "CUMULATIVE cap on input+output tokens summed over every LLM call "
            "made by one root run AND all of its descendants. Distinct from "
            "run_max_output_tokens_budget, which counts OUTPUT tokens for a "
            "SINGLE engine: each delegated child is a fresh engine with its own "
            "fresh per-run budget, so per-run bounds do not compose over "
            "delegation and a wide tree can spend an unbounded multiple of what "
            "any one run is allowed. When the cap is reached, further delegation "
            "is refused (the leader is told the budget is spent and finalizes on "
            "what it has); in-flight children are not aborted and the run can "
            "still write its answer, so this bound can never leave a run unable "
            "to finish. ``0`` means UNLIMITED. The default of 20000000 is a "
            "backstop, not the primary bound — max_subagent_runs_per_tree is "
            "expected to bind first in the ordinary runaway; this one catches "
            "the few-children-enormous-contexts shape instead. It is a judgement "
            "and not a measurement. Per-tenant overridable, and narrowable "
            "further by an access plan."
        ),
    )

 # ----- Candidate-answer preservation (keep first non-empty draft) -----
    terminal_candidate_preserve_enabled: bool = Field(
        default=False,
        description=(
            "Kill-switch for terminal-candidate preservation in the core "
            "pre-dispatch terminal-veto path. When True AND a terminal tool call "
            "is vetoed by the pre-dispatch verify seam, the first non-empty "
            "terminal-args draft is persisted as a durable per-run candidate "
            "(via the engine snapshot, so it survives cross-pod resume). If a "
            "later terminal dispatch regresses (required ``message`` empty / "
            "shorter than ``terminal_answer_min_message_chars`` while a "
            "substantive saved candidate exists) the loop flags "
            "``terminal_candidate.regressed`` (and re-vetoes once if repair "
            "budget remains). Core never auto-synthesises the answer body — only "
            "the existing latched corrective nudge is reused. Default False "
            "discards the candidate (bit-identical). Universal (generic over "
            "terminal args + the required-field predicate from terminal-contract "
            "metadata); horizontal-safe (durable snapshot, no module state)."
        ),
    )
    terminal_answer_min_message_chars: int = Field(
        default=0,
        ge=0,
        description=(
            "Regression floor for terminal-candidate preservation. A replacement "
            "terminal answer whose required ``message`` is shorter than this "
            "while a prior non-empty candidate exists is treated as 'regressed'. "
            "0 (default) = off (no floor; only a truly EMPTY replacement counts "
            "as regressed). Only consulted when "
            "``terminal_candidate_preserve_enabled`` is True."
        ),
    )
 # --- Output-token slice reservation for synthesis (budget channel only) ---
    terminal_synthesis_output_reserve_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "Final-turn-specific output-token floor. On the terminal / "
            "forced-final turn (where the terminal-tool nudge or backstop is "
            "active) the per-message output budget is floored at this many "
            "tokens so the model has room to emit message + refs + outcome. "
            "0 (default) = off (output budget unchanged). This is NOT a raise "
            "of the global ``llm_output_max_tokens_ratio`` (the binding cap is "
            "``context_window * ratio`` — a global raise can worsen context "
            "failures); it applies ONLY on the terminal/backstop turn."
        ),
    )
 # ----- IMemory subsystem — universal, per-tenant, scoped, searchable agent
 # memory. ALL default OFF / conservative so every tenant snapshot is
 # bit-identical until an operator opts in; a tenant that wants no
 # cross-session state uses session/task scope only.
 # See ``protocore.contracts.memory``. Dashboard-ready (Constants page
 # renders the toggles; admin memory API inspects/manages the records).
    memory_enabled: bool = Field(
        default=False,
        description=(
            "Master kill-switch for the IMemory subsystem. When False (default) "
            "the memory tools (remember/recall/forget) are NOT advertised to the "
            "model — they are registered pod-wide but hidden by the visibility "
            "policy, and refused at dispatch if called stale — and the auto-recall "
            "hook never fires, so every tenant is bit-identical to the pre-memory "
            "baseline. When True the tenant gets the scoped, searchable memory "
            "capability (tools + optional auto-recall), with the scope policy "
            "governed by ``memory_default_scope`` / ``memory_allowed_scopes``. "
            "Off-by-default + per-tenant override keeps the product universal."
        ),
    )
    memory_default_scope: Literal[
        "global", "user", "project", "session", "agent", "custom"
    ] = Field(
        default="session",
        description=(
            "Default :class:`~protocore.contracts.memory.MemoryScope` a "
            "``remember`` writes to (and the primary scope a ``recall`` reads) "
            "when the model does not pin an explicit scope. Default 'session' is "
            "the most-isolated scope (no cross-session leak). Product tenants "
            "may set 'user' / 'project' "
            "/ 'global' for durable cross-session memory. The host "
            "dispatcher injects the resolved value into ToolContext.metadata so "
            "pure-core tools stay RC-agnostic at invocation time."
        ),
    )
    memory_allowed_scopes: str = Field(
        default="global,user,project,session,agent,custom",
        description=(
            "Comma-separated allow-list of memory scopes the agent may "
            "request via the tool ``scope`` argument. The host dispatcher "
            "parses this into the per-call allow-list; a model request for a "
            "scope outside the list is rejected with a corrective tool error. "
            "Default permits all six scopes; a tenant that wants isolation "
            "narrows it to 'session' so a run cannot write/read cross-session "
            "memory even if the model asks. Stored as a string (not a list) to "
            "round-trip cleanly through the scalar LoopConstants catalog."
        ),
    )
    memory_write_similarity_threshold: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
        description=(
            "Dedup threshold for the two-stage idempotent "
            ":meth:`IMemory.write`: a candidate whose similarity to an existing "
            "record in the same (scope, scope_key, kind) bucket is >= this value "
            "is MERGED/SKIPPED instead of CREATEing a duplicate. v1 measures "
            "similarity lexically (FTS/trgm); a v2 vector backend uses cosine. "
            "0.85 is the lancedb-pro-derived default — high enough to only "
            "collapse near-identical restatements, low enough to catch obvious "
            "repeats. The store resolves this when ``write`` is called with "
            "``similarity_threshold=None``."
        ),
    )
    memory_max_records_per_scope: int = Field(
        default=0,
        ge=0,
        le=1_000_000,
        json_schema_extra={"zero_means_unlimited": True},
        description=(
            "Soft cap on the number of records the adapter retains per "
            "(tenant, scope, scope_key) bucket. 0 (default) = unbounded (rely on "
            "the future v2 decay/prune lane). A positive value lets the adapter "
            "trim the least-recently-accessed records beyond the cap on write "
            "(bounded growth without a background job). Conservative default "
            "preserves today's behaviour."
        ),
    )

 # ----- Universal resilience layer ----------------------------------------
 #
 # A backend-agnostic classify-then-act resilience layer over BOTH the LLM
 # provider calls and the tool/VM transport, plus active in-loop recovery.
 # Generalises the proven transport-stability
 # primitives — token-bucket failure-rate retry budget, deadline-aware
 # finalization reserve, jittered decorrelated backoff, classify-don't-retry
 # — into universal core knobs. Read by ``protocore.runtime.resilience``
 # (the policy + transport wrapper) and the host wiring (LLM client +
 # transport). EVERY default preserves current behaviour:
 # ``resilience_enabled=False`` makes the policy conservative, the
 # budget/backoff/reserve are all 0/off, and the recovery toggles are all
 # off → bit-identical to prior behaviour.
    resilience_enabled: bool = Field(
        default=False,
        description=(
            "Master kill-switch for the universal resilience layer "
            "(classify-then-act over LLM + tool/VM transport). When False "
            "(default) the policy returns conservative decisions and the "
            "transport wrapper degrades to a plain attempt-count loop with "
            "immediate re-issue — bit-identical to prior behaviour. Flip "
            "True per tenant (with the budget/backoff/reserve knobs) to "
            "engage the failure-rate budget + decorrelated backoff + "
            "deadline reserve."
        ),
    )
    resilience_backoff_base_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=30.0,
        description=(
            "Base for the universal decorrelated-jitter backoff between "
            "transport/LLM retries. 0.0 (default) → no sleep (immediate "
            "re-issue). A positive value enables AWS decorrelated jitter "
            "capped at "
            "``resilience_backoff_max_seconds`` (de-synchronises concurrent "
            "retriers storming the same host)."
        ),
    )
    resilience_backoff_max_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=120.0,
        description=(
            "Ceiling for the universal decorrelated-jitter backoff. Only "
            "consulted when ``resilience_backoff_base_seconds`` > 0.0. 0.0 "
            "falls back to the base (no growth)."
        ),
    )
    resilience_deadline_reserve_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=600.0,
        description=(
            "Finalization reserve (seconds): the universal policy refuses "
            "a transport/LLM retry that would leave less than this slice of "
            "the run's remaining wall-clock for a full final answer "
            "(deadline-aware retry; gRPC A6 'deadline applies across all "
            "attempts'). It ONLY ever causes an earlier give-up — it never "
            "raises the deadline. Inert (0.0 default) unless a remaining "
            "wall-clock budget is tracked (e.g. ``agent_max_seconds`` > 0)."
        ),
    )

 # ----- Active in-loop recovery (nudges) ---------------------------------
 #
 # Three active nudges turn a silent stall into a one-shot recovery
 # (post-tool empty-response, stream-stall break-it-smaller, thinking-only
 # prefill). All default-off. A run that ends without an answer is the run
 # wind-down's concern (``soft_stop_enabled``), which asks the MODEL for its
 # answer rather than assembling one on its behalf.
    resilience_post_tool_empty_nudge_enabled: bool = Field(
        default=False,
        description=(
            "Post-tool empty-response nudge. When True and the model returns "
            "an EMPTY assistant turn (no text, no tool calls, no reasoning) "
            "immediately AFTER executing tools, the loop injects a synthetic "
            "assistant('(empty)') + user('you executed tools but returned empty; "
            "process the results and continue') pair and re-streams ONCE — "
            "keeping the wire sequence API-valid (tool->assistant->user, never "
            "tool->user). Bounded by ``max_consecutive_empty_responses``. "
            "Distinct from the thinking-only-trap recovery (that path handles "
            "empty-WITH-reasoning). Default False = bit-identical."
        ),
    )
    post_tool_empty_nudge_assistant_text: str = Field(
        default="(empty)",
        description=(
            "Synthetic assistant-turn text inserted before the post-tool "
            "empty-response nudge so the wire sequence stays "
            "tool->assistant->user (never tool->user). Only used when "
            "``resilience_post_tool_empty_nudge_enabled`` is True."
        ),
    )
    post_tool_empty_nudge_user_text: str = Field(
        default=(
            "You executed tools but returned an empty response. Process the "
            "tool results above and continue: either call another tool or "
            "produce your answer."
        ),
        description=(
            "Corrective user-turn text for the post-tool empty-response nudge. "
            "Generic — no benchmark/tool/path coaching. Only used when "
            "``resilience_post_tool_empty_nudge_enabled`` is True."
        ),
    )
    request_manifest_inline_value_max_bytes: int = Field(
        default=8192,
        description=(
            "Size ceiling, in bytes of canonical JSON, for one part of a "
            "request manifest to be carried inside the manifest itself. A part "
            "over the ceiling — the ordered messages and the full tool "
            "definitions are the two that grow without bound — travels as its "
            "SHA-256 and its length, and its body goes to the blob store the "
            "host already runs, which is content-addressed so the same body "
            "stored twice costs one object. Raising this makes a manifest "
            "self-contained at the cost of megabytes per provider call on a "
            "long run; lowering it to 0 sends every part to the store. It "
            "changes what a manifest CARRIES, never what was sent: the digests "
            "and the manifest id are identical either way."
        ),
    )
    tool_result_unknown_outcome_placeholder: str = Field(
        default=(
            "The outcome of this tool call was never recorded: the run stopped "
            "after the call was dispatched and before its result was written. "
            "The call may have completed and its effects may already be in "
            "place. Check the current state before issuing it again."
        ),
        description=(
            "Content of the tool_result a resumed run substitutes for a call it "
            "had already dispatched when it stopped. NOT an error result: the "
            "call is not known to have failed, and presenting it as a failure "
            "invites the model to repeat a side effect that already happened. "
            "Used for tools whose repeat is not known to be harmless."
        ),
    )
    tool_result_unknown_outcome_repeatable_placeholder: str = Field(
        default=(
            "This tool call produced no recorded result: the run stopped while "
            "it was in flight. The tool only reads state, so issuing it again "
            "is safe."
        ),
        description=(
            "Content of the tool_result a resumed run substitutes for an "
            "in-flight call to a tool whose repeat is harmless. Same honesty as "
            "the general unknown-outcome text, minus the warning the model does "
            "not need: repeating a read changes nothing."
        ),
    )
    tool_result_approval_denied_placeholder: str = Field(
        default=(
            "This tool call was refused and was never executed. Nothing was "
            "changed by it. Do not issue it again unchanged; find another way "
            "or say why it was needed."
        ),
        description=(
            "Content of the tool_result written for a call an operator refused "
            "outright while resuming the run. Distinct from the abandoned "
            "placeholder: abandoning says no decision will ever come, while "
            "this says a decision was made and it was no. The model is told "
            "both that nothing happened and that repeating the call verbatim "
            "is not the way forward, which is what stops a refusal from "
            "becoming a retry loop."
        ),
    )
    pending_interrupt_ttl_seconds: int = Field(
        default=0,
        ge=0,
        description=(
            "How long a parked interrupt — an approval a person owes a "
            "decision on, a question a tool is waiting on — stays answerable, "
            "in seconds. Zero, the default, means it never expires: an "
            "operator decision may legitimately take a week, and a run that "
            "quietly stopped being resumable overnight is worse than one still "
            "waiting. A host that does have a deadline sets it here: the "
            "expiry is stamped on every interrupt the run parks, and a "
            "resolution that arrives after it is refused — except abandoning "
            "it, which stays available so an expired wait can still be "
            "cleared rather than stranding the run on it."
        ),
    )
    tool_result_approval_abandoned_placeholder: str = Field(
        default=(
            "This tool call was never approved and was never executed. Nothing "
            "was changed by it. Decide whether it is still needed before "
            "issuing it again."
        ),
        description=(
            "Content of the tool_result written for a call that was parked at "
            "an approval gate when the caller resumed the run while abandoning "
            "the approval. Not an error result and not an unknown outcome: the "
            "call demonstrably did not run, and saying so is what stops the "
            "model from treating a decision nobody made as a failure."
        ),
    )

    # ----- Live-run guardrails and interaction (all default off) -----
    loop_guard_enabled: bool = Field(
        default=False,
        description=(
            "When true, a repeating text or thinking tail is cut from the "
            "live stream and identical tool+args calls stop being executed "
            "before max_iterations is burned. Off by default so existing "
            "tenants keep prior loop behaviour."
        ),
    )
    loop_guard_nudge_max: int = Field(
        default=1,
        ge=0,
        description=(
            "How many times the loop may nudge the model to change course "
            "after a repeating stream or identical tool call before the "
            "turn ends with a refused notice."
        ),
    )
    loop_guard_repeat_window_tokens: int = Field(
        default=32,
        gt=0,
        description=(
            "Token-sized window used to detect a repeating passage inside "
            "one streamed answer or thinking channel."
        ),
    )
    loop_guard_repeat_min_chars: int = Field(
        default=24,
        gt=0,
        description=(
            "Minimum character length of a passage before the repeating-"
            "stream detector may fire. Short echoes are ignored."
        ),
    )
    loop_guard_identical_tool_limit: int = Field(
        default=3,
        gt=0,
        description=(
            "How many times the same tool with the same canonical arguments "
            "may execute in one turn before further identical calls are "
            "recorded as results and not run."
        ),
    )
    result_eviction_enabled: bool = Field(
        default=False,
        description=(
            "When true, unmarked Read/Grep tool results are replaced with "
            "placeholders on the next LLM request. Persist keeps the full "
            "result. Off by default."
        ),
    )
    result_eviction_tool_names: tuple[str, ...] = Field(
        default=("Read", "Grep", "read", "grep"),
        description=(
            "Tool names whose results result-eviction may replace with a "
            "placeholder in the next LLM request. The default names the "
            "read-shaped tools of a coding backend, but the set is a TENANT "
            "policy, not a core invariant: a backend whose bulky repeated "
            "results come from other tools (a world-observation tool in a "
            "simulation, a report query in an analytics agent) names them "
            "here instead. An empty tuple does NOT switch eviction off — it "
            "falls back to whatever this deployment declared as its "
            "workspace-inspection tools, which is a wider set than the names "
            "above and not a narrower one. Switching eviction off is "
            "``result_eviction_enabled``."
        ),
    )
    result_eviction_keep_marked: bool = Field(
        default=True,
        description=(
            "When result eviction is on, results the model marked useful "
            "stay verbatim in the next LLM request."
        ),
    )
    run_settled_enabled: bool = Field(
        default=False,
        description=(
            "When true the loop emits a run_settled event only after "
            "compaction, retry and follow-up placement are finished. Off "
            "by default: clients keep using message_stop / run_completed."
        ),
    )
    steer_follow_up_enabled: bool = Field(
        default=False,
        description=(
            "When true, steer (after the current tool batch, before the next "
            "LLM call) and follow_up (after run_settled) queues are active. "
            "Off by default."
        ),
    )
    steer_default_mode: Literal["one-at-a-time", "all"] = Field(
        default="one-at-a-time",
        description="How many pending steer items are placed in one insertion.",
    )
    follow_up_default_mode: Literal["one-at-a-time", "all"] = Field(
        default="one-at-a-time",
        description="How many pending follow-up items are placed in one insertion.",
    )
    max_queued_items: int = Field(
        default=8,
        gt=0,
        description="Maximum pending steer plus follow-up items on one session.",
    )
    max_queued_chars: int = Field(
        default=8000,
        gt=0,
        description="Maximum characters of one queued steer or follow-up item.",
    )

    # ----- Long work, operator control, context (all default off) -----
    background_tasks_enabled: bool = Field(
        default=True,
        description=(
            "Master switch for the session work pool: the place a piece of "
            "work runs when the caller is not going to sit inside it. Two "
            "things draw on it. A shell command may run as a session-scoped "
            "background task whose process group outlives the turn that "
            "started it, and a delegation may be launched into the pool "
            "instead of awaited, so the leader is handed the task's address "
            "at once and woken when it settles.\n\n"
            "On by default. It was off while the pool was only an option for "
            "Bash, and leaving it off once delegation started drawing on the "
            "same switch made the product's own answer to a long child run "
            "unreachable: a background delegation was refused, the caller "
            "read the refusal as advice and re-issued the same batch inline, "
            "and the run spent the child's whole duration blocked in the tool "
            "it had asked not to block in. An installation that wants neither "
            "long-running commands nor detached delegation turns it off, and "
            "both fall back to running in the turn."
        ),
    )
    child_run_retire_grace_seconds: float = Field(
        default=3.0,
        ge=0.0,
        description=(
            "Seconds a finishing child run allows its own background tasks to "
            "end before they are forced. Spent inside the child's own time "
            "budget, not on top of it, so a child that retires slowly is late "
            "rather than over its ceiling."
        ),
    )
    execution_profile_plan_enabled: bool = Field(
        default=False,
        description=(
            "When true, execution_profile=plan is a published tool allowlist "
            "intersected with existing visibility. Off by default."
        ),
    )
    execution_profile_plan_tools: str = Field(
        default="Read,Glob,Grep,WebFetch,AskUser",
        min_length=1,
        description=(
            "Comma-separated tool names advertised under the plan profile. "
            "Write/Edit/Bash-class names must be omitted for a read-only plan."
        ),
    )
    permission_widening_enabled: bool = Field(
        default=False,
        description=(
            "When true, an approval may widen to a program or multiplexer "
            "verb for one plain invocation. Off by default."
        ),
    )
    permission_widening_multiplexer_verbs: str = Field(
        default="git,go,npm,pnpm,yarn,docker,kubectl,helm,make,cargo,uv,pip,terraform",
        min_length=1,
        description="Comma-separated programs whose first argument is a verb.",
    )
    compaction_reserve_tokens: int = Field(
        default=16384,
        gt=0,
        description="Compact when context tokens exceed the window minus this reserve.",
    )
    request_context_safety_tokens: int = Field(
        default=1024,
        ge=0,
        description=(
            "Tokens kept unused when fitting a complete provider request to the model "
            "context window, covering provider-side framing and tokenizer differences."
        ),
    )
    compaction_manual_enabled: bool = Field(
        default=False,
        description=(
            "When true, an operator /compact or POST compact writes a "
            "checkpoint the next LLM request cannot read through. Off by default."
        ),
    )
    rules_discovery_enabled: bool = Field(
        default=False,
        description=(
            "When true, nested AGENTS.md files are discovered and their "
            "bodies inject only after a filesystem-tool touch. Off by default."
        ),
    )
    rules_max_body_bytes: int = Field(
        default=8192,
        gt=0,
        description="Maximum bytes of one AGENTS.md body injected into the prompt.",
    )
    rules_max_active: int = Field(
        default=16,
        gt=0,
        description="Maximum nested rule bodies active on one session.",
    )
    rules_workspace_trust: Literal["never", "allowlist", "always"] = Field(
        default="never",
        description=(
            "Whether a workspace-written AGENTS.md may activate. never is "
            "the multi-tenant default."
        ),
    )
    rules_skip_dir_names: str = Field(
        default="node_modules,vendor",
        description="Comma-separated directory names skipped during discovery.",
    )
    skills_hot_reload_enabled: bool = Field(
        default=False,
        description=(
            "When true, the next run rebuilds the skill index from the store "
            "instead of a process-lifetime cache. Off by default."
        ),
    )
    tool_result_split_enabled: bool = Field(
        default=False,
        description=(
            "When true, tool results keep a short model content and a UI "
            "details payload. Off by default."
        ),
    )
    tool_result_content_max_chars: int = Field(
        default=8000,
        gt=0,
        description="Maximum characters of tool result content sent to the next LLM request.",
    )
    tool_result_stale_trim_enabled: bool = Field(
        default=False,
        description=(
            "When true, a tool result the run has moved past is cut to its "
            "head in the next LLM request, with a line saying how much was "
            "kept, how much went and that the tool can be called again. "
            "Age-aware, unlike ``tool_result_split_enabled``: the newest "
            "results and the latest round of calls are never touched. Off by "
            "default, which is also what keeps it from cutting twice with "
            "tier-1 truncation: tier-1 moves an over-threshold result out of "
            "DURABLE history into a blob when the window is already tight, "
            "while this rewrites only the outbound copy, and the two are sized "
            "by different thresholds that no invariant relates. They compose "
            "safely — a compacted placeholder is never rewritten here, and "
            "persist keeps the whole value either way — but a deployment that "
            "turns this on is choosing to send the model less of what it "
            "already read, and that is not a default anyone should inherit. "
            "It does NOT delay compaction: the compaction gate measures the "
            "whole durable transcript, not the trimmed request view, so this "
            "buys a smaller and cheaper prompt at the provider and the same "
            "number of compactions."
        ),
    )
    tool_result_fresh_count: int = Field(
        default=6,
        ge=0,
        description=(
            "How many of the newest tool results stale-trimming leaves alone, "
            "however long they are, on top of the latest round of calls, which "
            "is exempt whatever its size. This is the window in which the "
            "model is still working from what it read, so cutting inside it "
            "takes away the result the run is about to use."
        ),
    )
    tool_result_stale_max_chars: int = Field(
        default=2000,
        gt=0,
        description=(
            "Head kept of a tool result stale-trimming cuts. A result shorter "
            "than this is never cut: there is nothing to win."
        ),
    )
    tool_result_stale_trim_batch_chars: int = Field(
        default=40000,
        ge=0,
        description=(
            "How much trimmable excess must stand in the view before stale-"
            "trimming does anything. Every trim changes the prompt prefix and "
            "so costs a cache miss on the whole request, which is worth paying "
            "for a batch of results and not for one — so the rule waits until "
            "there is a batch."
        ),
    )
    tool_result_stale_trim_window_share: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "The stale-trim batch as a share of the window: the threshold is "
            "the larger of ``tool_result_stale_trim_batch_chars`` and this "
            "share of ``model_context_window`` in tokens, at "
            "``token_count_chars_per_token_latin`` characters a token. A fixed "
            "batch that suits a 128k window is a drip on a million-token one, "
            "and every trim rewrites the provider's cache of everything after "
            "it, so there a run should trim seldom and in large steps. 0 keeps "
            "the fixed batch."
        ),
    )
    tool_result_image_keep: int | None = Field(
        default=3,
        ge=0,
        description=(
            "How many of the newest images tool results returned ride in a "
            "request. An older one is taken out of the copy sent to the "
            "provider and named in its result's text instead; the history "
            "keeps it. A computer-use run takes a screenshot after every "
            "action, each priced at over a thousand tokens, and only the last "
            "few say what the screen looks like now. None keeps every image."
        ),
    )
    tool_result_image_evict_batch: int = Field(
        default=2,
        ge=1,
        description=(
            "How many tool images leave the request at once when the newest "
            "``tool_result_image_keep`` are exceeded. Taking one out per step "
            "would change an earlier part of the prompt on every request and "
            "lose the provider's cache of everything after it each time; "
            "waiting until this many are over the limit keeps between "
            "``tool_result_image_keep`` and that plus this minus one images in "
            "view, and moves the prefix once per batch. 1 evicts as soon as the "
            "limit is passed."
        ),
    )
    tool_result_stale_trim_min_share: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "The smallest share of the request view a stale-trim must save. "
            "A cache hit is found only at a breakpoint or a few blocks short "
            "of one, and with breakpoints on the system prompt and the last "
            "messages a cut further back loses the whole conversation: the "
            "provider writes it into its cache again at about 1.25 times the "
            "input price instead of reading it at about 0.1. So the batch's "
            "saved characters must be at least this fraction of every "
            "character the view carries. At 0.25 a trim is repaid within about "
            "fifty calls; a few pages cut in a long context, which would take "
            "hundreds, never happen. 0 turns the rule off and leaves only the "
            "batch threshold."
        ),
    )
    tool_result_stale_trim_protected_prefixes: str = Field(
        default="Cite exactly:,Cite:,cite_as:,Source:",
        description=(
            "Comma-separated line prefixes stale-trimming carries over "
            "verbatim from the part of a result it cuts. A result that tells "
            "the model how to cite what it read loses that line with the body "
            "otherwise, and a citation the model cannot see is one it invents. "
            "The session seed's default masking rule keeps the same lines from "
            "the tool results of older turns. Empty turns the carry-over off."
        ),
    )

    step_settings_event_enabled: bool = Field(
        default=False,
        description=(
            "When true, every request the loop builds for a model step is "
            "preceded by a step_settings event carrying the settings it was "
            "built with (model, provider rung, thinking and effort, tool "
            "surface and policy digests, rules mark, limits) and the names of "
            "those that changed since the step before. The record is kept on "
            "the engine and in the snapshot either way; this only puts it on "
            "the event stream. Off by default, so a reader that does not know "
            "the event is never sent one."
        ),
    )

    # ----- Intent, ledger, session tree, lanes (all default off) -----
    intent_settlement_enabled: bool = Field(
        default=False,
        description=(
            "When true, a mutating tool commits an intent with reserved "
            "result ids before dispatch. Off by default."
        ),
    )
    intent_never_replay_tools: str = Field(
        default="Write,Edit,Bash,Finalize,AppendFile",
        min_length=1,
        description="Comma-separated tool names whose crash must not replay.",
    )
    intent_repeat_safe_tools: str = Field(
        default="Read,Grep,Glob,ToolSearch",
        description=(
            "Comma-separated tool names whose repeat is harmless, so a call "
            "interrupted mid-flight may be re-issued without checking what it "
            "left behind. Decides two things: whether a call pays for a "
            "durability write before it is made, and which of the two "
            "unknown-outcome texts a resumed run gives the model. Only tools "
            "that read state belong here; delegation does not, because a "
            "repeated delegation starts a second subtree."
        ),
    )
    usage_ledger_enabled: bool = Field(
        default=False,
        description=(
            "When true, every settled attempt appends a usage row including "
            "fail, retry, and compaction. Off by default."
        ),
    )
    lanes_enabled: bool = Field(
        default=False,
        description=(
            "When true, a session has a main lane plus optional extra lanes "
            "with exclusive per-lane locks. Off by default."
        ),
    )
    lanes_max_per_session: int = Field(
        default=4,
        gt=0,
        description="Cap on lanes in one session including main.",
    )
    typed_hooks_enabled: bool = Field(
        default=False,
        description=(
            "When true, registrations on the lifecycle seam run at the "
            "coordinates they were placed on. Off by default."
        ),
    )
    telemetry_spans_enabled: bool = Field(
        default=False,
        description=(
            "When true, run/turn/step/tool/compact/hook spans are recorded. "
            "Off by default."
        ),
    )

    @classmethod
    def long_run(cls, **overrides: object) -> Self:
        """Constants for runs of hundreds of turns: :data:`LONG_RUN_LOOP_GUARD` over the defaults.

        The loop guard is switched on with limits that do not mistake a long
        run's honest repetition for a loop. ``overrides`` win over the preset,
        exactly as they would over the defaults.
        """
        return cls.model_validate({**LONG_RUN_LOOP_GUARD, **overrides})

    @model_validator(mode="after")
    def _validate_relationships(self) -> Self:
        if self.request_context_safety_tokens >= self.model_context_window:
            raise ValueError(
                "request_context_safety_tokens must be < model_context_window"
            )
 # routine trigger must be strictly below emergency cliff
        if self.compaction_trigger_ratio >= self.compaction_emergency_ratio:
            raise ValueError(
                "compaction_trigger_ratio must be < compaction_emergency_ratio"
            )
 # the effective trigger sits below the output reserve (where the provider
 # keeps one inside the window) and a turn's headroom; leave room for both, or
 # there is no prompt size compaction could aim at
        output_reserve_ratio = (
            self.llm_output_max_tokens_ratio
            if self.provider_reserves_output_in_context_window
            else 0.0
        )
        if self.session_seed_fold_target_ratio >= self.session_seed_fold_trigger_ratio:
            raise ValueError(
                "session_seed_fold_target_ratio must be < session_seed_fold_trigger_ratio"
            )
        if (
            self.session_memory_running_summary_token_cap > 0
            and self.session_memory_fold_max_output_tokens
            > self.session_memory_running_summary_token_cap
        ):
            raise ValueError(
                "session_memory_fold_max_output_tokens must be <= "
                "session_memory_running_summary_token_cap when the cap is set"
            )
        if self.compaction_ledger_min_tokens > self.compaction_ledger_max_tokens:
            raise ValueError(
                "compaction_ledger_min_tokens must be <= compaction_ledger_max_tokens"
            )
        if output_reserve_ratio + self.compaction_trigger_turn_headroom_ratio >= 1.0:
            raise ValueError(
                "llm_output_max_tokens_ratio + compaction_trigger_turn_headroom_ratio "
                "must be < 1.0 while provider_reserves_output_in_context_window is set"
            )
 # combined overhead budgets must leave room for history
        fixed_overhead = (
            self.system_prompt_max_ratio
            + self.skill_index_budget_ratio
            + self.loaded_skills_ratio
            + self.tool_definitions_ratio
            + self.user_context_ratio
        )
        if fixed_overhead >= 1.0:
            raise ValueError(
                "system + skill + tool + user budgets must sum to < 1.0"
            )
 # stall threshold must be strictly less than idle timeout —
 # otherwise the warning-vs-abort distinction collapses.
        if (
            self.llm_stream_stall_threshold_seconds
            >= self.llm_stream_idle_timeout_seconds
        ):
            raise ValueError(
                "llm_stream_stall_threshold_seconds must be < "
                "llm_stream_idle_timeout_seconds"
            )
 # the reasoning-aware extended idle
 # timeout MUST be at least as large as the baseline idle timeout
 # so it can only widen the watchdog window, never tighten it.
        if (
            self.llm_stream_reasoning_idle_timeout_seconds
            < self.llm_stream_idle_timeout_seconds
        ):
            raise ValueError(
                "llm_stream_reasoning_idle_timeout_seconds must be >= "
                "llm_stream_idle_timeout_seconds"
            )
 # Universal resilience monotonic invariants. The backoff
 # ceiling must not sit below the base when growth is enabled
 # (else the decorrelated-jitter cap would clamp below its own
 # floor). Inert when base is 0.0 (no backoff configured).
        if (
            self.resilience_backoff_base_seconds > 0.0
            and self.resilience_backoff_max_seconds > 0.0
            and self.resilience_backoff_max_seconds
            < self.resilience_backoff_base_seconds
        ):
            raise ValueError(
                "resilience_backoff_max_seconds must be >= "
                "resilience_backoff_base_seconds when backoff is enabled"
            )
        return self


def override_text(rc: object, name: str) -> str:
    """The model-facing text constant ``name`` of ``rc``, its default when blank.

    A text the host overrides to the empty string, or to whitespace only, means
    "the default", not "say nothing": a refusal the model reads must say something. ``rc`` is
    duck-typed — a run wired without constants gets the defaults.
    """
    value = getattr(rc, name, None)
    if isinstance(value, str) and value.strip():
        return value
    default = LoopConstants.model_fields[name].default
    return default if isinstance(default, str) else ""


@runtime_checkable
class RuntimeConstantsProvider(Protocol):
    """Provider Protocol — the host reads PG, watches Redis, builds snapshots.

    Per-tenant call. Snapshot is always fresh-as-of-now (provider handles
    cache invalidation under the hood).
    """

    async def get(self, tenant_id: str) -> LoopConstants:
        """Return the latest snapshot for ``tenant_id``."""
        ...


__all__ = [
    "LONG_RUN_LOOP_GUARD",
    "LoopConstants",
    "RuntimeConstantsProvider",
    "override_text",
]
