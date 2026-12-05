# Bounded execution

Use this reference when implementing or repairing behavior. An authorized Task
Contract and its current evidence are the starting point. Do not regenerate
Genesis or reclassify an unchanged contract at each PIV.

## PIV scope and proof ownership

Plan one PIV unit around one observable behavior, its Success Criterion or parent
check references, exclusions, and exact Validation Checks. Implement one vertical
slice through the necessary layers, then validate it before starting the next
unit. A unit's local completion uses the smallest sufficient L0 Structural, L1
Unit, and L2 Component / Seam checks; it does not close a root Success Criterion
or final Acceptance.

L3 Integration and L4 System checks remain owned by the existing package, phase,
Ralph, or Acceptance owner. A full user journey cannot be relabeled L2 to obtain
local completion. If only a parent-level check can falsify a claim, record the
local contribution and leave that parent obligation pending. Keep status measures
separate: locally validated PIV units, parent integration obligations proven, and
Success Criteria met for the current candidate.

Local Validation Check PASS is not final Acceptance and does not claim a root
Success Criterion is met. Existing `acceptanceGates`
and `acceptanceResults` remain strict v1 compatibility field names; their names
do not turn a child result into Acceptance.

## Evidence sufficiency before reclaim

A local PASS needs sufficient retained proof: check identity, command or action,
candidate and relevant input identity, fixture/config/runner identity when they
matter, expected versus observed outcomes, exit or timeout status, and precise
evidence references. A hash, exit code, or agent-written PASS summary alone is
not enough. Incomplete capture, zero relevant tests, skipped required assertions,
or unbound observations are BLOCKED or unknown, never PASS.

Seal required evidence before reclaiming optional diagnostics, scratch, or
regenerable output. Success-boundary compaction preserves required evidence,
unresolved failure material, active ownership, pins, and immutable contracts; it
does not replace explicit project cleanup. Do not discard failure evidence because
another unit passed. Prefer referring to shared sealed proof over copying payloads.

## Plan, implement, validate

1. Plan one observable behavior with an exact Validation Check. For risky existing
   behavior, capture the regression or characterization before changing it.
2. Implement one vertical slice through the necessary layers. Run its focused
   checks before starting the next behavior; avoid separate batches of all tests,
   all interfaces, and all implementations.
3. Validate with fresh commands appropriate to the change. Evidence includes the
   command, result, relevant input identity, and bounded output reference. Reuse
   declared unchanged inputs only where the owning validator supports it; never
   reuse an old PASS as a generic validation cache.
4. After a successful local unit, preserve retained proof and a bounded
   continuation projection, then reclaim only eligible optional payloads. For
   resume, no-progress limits, and delegation, read [run-state.md](run-state.md).

## Causal grounding and boundary-first design

Before changing a nontrivial boundary, inspect the actual entrypoint, a
representative caller, the state owner, the relevant downstream consumer, and
cleanup/error behavior. Record concise source or test references for the data or
state transformation and the invariant that must survive. Sketch the caller's
smallest sufficient input/output shape and establish ownership, error behavior,
lifecycle, and compatibility before adding an abstraction. Stop when the bounded
decision is supported; filenames or a full-repository scan are not a behavioral
model.

Apply the Minimum Code Gate before adding machinery. Check repository behavior,
platform/runtime capabilities, and installed dependencies, then prefer repairing
the existing owner, eliminating duplication, or using one focused function or
seam. New code is justified when it enforces a required invariant or meaningfully
reduces caller knowledge. Never remove trust-boundary checks, compatibility,
recovery, accessibility, or required validation to reduce surface area. Do not
create a second Task Contract, workflow ledger, glossary authority, or mandatory
report when an existing record or reference is sufficient. Do not add a checked-in
unimplemented scaffold, speculative extension point, or blanket refactor merely
to make a unit appear structured. No separate blast-radius database or score is
needed when the existing impact/proposition record is sufficient.

For changes involving shared APIs, serialized state, cleanup, concurrency,
external boundaries, or costly reversal, name each material dependency and safety
proposition in the existing Plan, Prediction, or PIV record. Use the smallest
real-code probe that could falsify each proposition. If the only sufficient proof
is L3 or L4, assign it to the existing parent owner; local progress cannot erase
that obligation.

## Direct real-artifact proof and compact decision provenance

Every behavioral check names the claim and observable surface that could refute
it. Invoke the real changed function, module, CLI, or controlled live component;
do not use a fake reimplementation, path existence, green build, stale screenshot,
mtime, self-authored receipt, or worker report as behavioral proof. For UI or CLI
work, seed state, select the intended instance by stable identity, perform the
relevant action, and observe fresh state. A real artifact or focused L2 seam is
sufficient for a bounded PIV; broader user-journey evidence remains parent-owned.

For bug fixes, compare the failing baseline with the corrected behavior. For
storage or performance claims, use a matched comparison with the same data,
configuration, environment, and measurement boundaries. New behavior needs a
specified observable result; when no historical baseline exists, do not invent
one. Incomplete observations are BLOCKED or unknown, never PASS.

Record material decisions as compact decision provenance and local learning in
the existing planning, prediction, run, or receipt record: chosen mechanism,
reason, supporting evidence, affected scope, result, and any superseded decision.
Keep provenance concise and bounded; do not add a
thought transcript, per-tool journal, second ledger, or one record per chat.

Use risk-scaled adversarial checks: for high-risk PIV work, request a focused
challenge to the crucial invariant or observation method before closure when the
required capability exists. The
challenger inspects the actual candidate artifacts and Task Contract. Cheap
mechanical units do not need a panel, and required assurance cannot be waived;
unavailable preferred assurance is disclosed. Cross-model diversity is optional
unless the Task Contract requires it; role labels alone never establish
independence. Existing Review remains the final change-review owner.

DIRECT work needs its action and proof, with no capsule, Ralph, prediction, or
placeholder record by default. BOUNDED work keeps its existing acceptance
contract semantics. Add a Work Capsule only for dispatch, handoff, or resumption.
WORKSTREAM adds a Work
Package with bounded children and integration gates. EPIC uses the epic skill.
File count, time estimates, provider, model, and harness do not determine class.

Comments explain non-obvious intent, constraints, and invariants; remove comments
that restate code. Prefer readable deep modules and local ownership to arbitrary
file splitting.

For uncertain or risky mechanisms, read [prediction.md](prediction.md). A cheap
discriminating probe can use the hidden
[prototype skill](../../nsp-prototype/SKILL.md); it never authorizes production
edits. For actual continuation or delegation, read [run-state.md](run-state.md).
Neither reference is a default read for clear DIRECT work.

Required independence or fresh-context assurance needs evidence and blocks
acceptance when unmet. Preferred assurance permits disclosed reduction. Role
labels do not prove independence or assign a provider. The deterministic CLI
validates structure and records; the agent owns design and semantic judgment.

Handoff with changed behavior, exact validation and residual risk. Keep bot state
as compact fields and references; render human prose only for a human audience.
