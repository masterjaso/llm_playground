# Planning readiness

The agent owns readiness and decision authority. Deterministic tooling validates
and renders supplied records. Use the existing version 1 planning record;
optional `dependsOn` preserves existing records. A Task Contract remains the
single whole-task authority, and a PIV unit remains a bounded behavior and proof
boundary. Do not create a second contract, criterion ledger, or decision journal.

## Evidence before decisions
For WORKSTREAM, EPIC, or material uncertainty, complete [discovery.md](discovery.md) first. Bind only verified fact IDs and resolved decisions. Investigate repository/environment facts and constraints before asking a human. Never mark an unknown fact as an assumption.

For a nontrivial boundary, apply causal grounding: inspect the actual entrypoint, a
representative caller, the state owner, the downstream consumer, and
cleanup/error behavior. Record concise source or test references for the data or
state transformation, the invariant that must survive, and the caller's smallest
sufficient input/output shape. Establish ownership, error behavior, lifecycle,
and compatibility before selecting an abstraction. Stop once the bounded
decision is supported; full-repository exploration is not a readiness
requirement.

| Category | Treatment |
|---|---|
| `discoverable_fact` | Inspect scoped source, environment, or authoritative evidence. Inaccessible required evidence can be `blocking` with `agent_selectable` authority; it is not a preference question. |
| `repository_constraint` | Apply the authoritative local rule or compatibility fact. |
| `implementation_choice` | Choose a safe reversible default within authorized scope. |
| `user_decision` | Ask only when outcome, risk, cost, or irreversible scope needs human authority. |
| `external_authority_decision` | Obtain evidence from the actual authority or block. |

Authority is `agent_selectable`, `human_preferred`, `human_required`, or `external_required`. Resolve the first from evidence and safe defaults; use a recorded recommendation/fallback for optional preference. Required authority cannot be assumed from elapsed time or convenience.

## Dependency frontier
Record `dependsOn` IDs when an item relies on another. Resolve prerequisites before dependents. Unknown IDs, cycles, and unresolved prerequisites cannot support a ready dependent. Ask only material `user_decision` items with `human_required` authority on the currently resolvable frontier. Include recommendation, rationale, fallback, and impact. Do not ask downstream questions whose alternatives depend on an unanswered prerequisite. Continue independent investigation while waiting when possible.

After new evidence or an answer, revisit affected descendants. Preserve unrelated verified facts and settled decisions. Do not regenerate discovery, the whole register, or the Task Contract merely because a new turn arrived.

## PIV readiness and parent proof

A ready PIV unit has one observable outcome, explicit exclusions, reachable
dependencies, executable setup, a decidable result, and the smallest sufficient
local Validation Checks. Classify checks by observed scope: L0 Structural, L1
Unit, or L2 Component / Seam for local completion; L3 Integration and L4 System
remain obligations of the existing package, phase, Ralph, or Acceptance owner.
Record parent references when a broader check is needed. A local PASS contributes
evidence but cannot be projected to root Success Criteria met or final Acceptance;
a local PASS does not claim either. Do not relabel a full journey as L2, and do
not admit a unit with unresolved material setup or ownership ambiguity. Bind each
unit to exact Success Criterion and Validation Check identities, including
parent-owned L3/L4 obligations that remain open. Evidence sufficiency,
success-boundary compaction, bounded resume, and no-progress limits are part of
execution and continuation guidance in [execution.md](execution.md) and
[run-state.md](run-state.md).

## Minimum-change and impact decisions

Apply the existing Minimum Code Gate before adding machinery. Inspect repository
behavior, platform/runtime capabilities, and installed dependencies; prefer an
existing owner, a focused function or seam, or removal of duplicated state. New
code needs a concrete invariant or caller-knowledge benefit. Preserve trust
boundaries, compatibility, error recovery, accessibility, and required checks.
For shared APIs, serialized state, cleanup, concurrency, external boundaries, or
costly reversal, name material dependencies and safety propositions, then bind
the smallest real-code probe that could falsify each one. If the required proof
is parent-level, keep that obligation open in the plan.

## Record and result
Each material entry carries `id`, `item`, `category`, `authority`, `resolution`, `source`, `confidence`, `reversibility`, `fallback`, `downstreamImpact`, `reviewTrigger`, and `status`. Optional `dependsOn` names prerequisites. `recommendation` and `rationale` are required for `clarification_required`. Keep evidence precise and defaults visibly reversible. For each material mechanism, use the existing planning, prediction, or run record for the chosen option, reason, supporting evidence, affected scope, result, and superseded decision; do not add a parallel provenance log.

Statuses are `resolved`, `assumed`, `clarification_required`, `blocking`, and `deferred`. Assumptions are authorized choices/fallbacks, never invented facts. Deferred items cannot hide required acceptance prerequisites.

- `READY`: all material items resolved from supplied or discovered evidence.
- `READY_WITH_ASSUMPTIONS`: only visible authorized reversible assumptions/fallbacks remain, with impact and review trigger.
- `CLARIFICATION_REQUIRED`: a material human-required user decision can be answered interactively; ask before executable handoff.
- `BLOCKING_INPUT_REQUIRED`: required authority, evidence, sensitive input, or policy resolution is unavailable without an authorized fallback. Name the exact missing input/owner.

## Handoff
Normal output is one self-contained execution contract. Include binding resolutions, authorized assumptions, fallbacks/review triggers, gates, and evidence IDs. State the claim and observable surface for each behavioral check. For risky work, request a focused challenge to the crucial invariant or observation method when the required capability exists; required assurance blocks when unmet and unavailable preferred assurance is disclosed. Blocking/clarification entries produce a clearly non-executable planning result.

`--expanded` requests inspection detail; `--persist-record` explicitly copies the canonical record. Keep bot decisions structured, not repeated prose packs. Reject malformed records, invalid enums, duplicate IDs, dependency errors, assumed facts, and readiness contradictions.
