---
name: nsp-epic-execution
description: Runs large multi-phase initiatives with progressive elaboration, milestone gates, Ralph continuation state, PIV and ATDD validation, and resumable handoffs. Use when work is an EPIC, migration, roadmap, release-hardening effort, or several dependent workstreams that must continue across sessions. Do not use for a single bounded implementation, prompt-only planning, or ordinary PR review.
user-invocable: false
---

# Epic execution

## Outcome
Carry an authorized EPIC `Task Contract` through dependent phases and
integration obligations. The original primary owns it; delegated workers execute only their envelope and never initiate another epic. Their bounded envelope
cannot start another orchestration stack.

## Workflow
Read [run-state.md](../nsp-prompt-router/references/run-state.md) and
[execution.md](../nsp-prompt-router/references/execution.md). Reuse the run,
immutable authorized `Task Contract` revision, claims, and phase state. Ralph
lives at `.nsp/artifacts/tmp/ralph/<id>/`; `.docs/roadmap/**` contains durable
intent, never in-flight state.

Elaborate only the active phase. Retain coarse future objectives/dependencies
without repeated expansion. Each phase uses observable ATDD gates and vertical
PIV feedback. A delegated phase or unit carries a bounded goal, write boundary,
exact Success Criterion and Validation Check references, accessible context,
check recipe, prohibited actions, return shape, and inherited retry/resource
policy. Relay dependency outputs, verify context access before dispatch, and keep
one effective writer per mutable scope. Bound dispatch and in-flight work to
actual capacity; pause dispatch when a shared prerequisite would make every new
worker fail.

At safe coordination points, consume existing receipts and reconcile event/
attempt identity plus the current generation, claims, contract revision, and
candidate before integrating output. Deduplicate completions. Late or replaced
worker output cannot overwrite newer state, and every child has a terminal or
explicitly unresolved disposition. Inspect liveness read-only; resuming a worker
is not a status probe. Continue ready independent units, not blocked descendants.
Honor no-progress limits and bounded resume budgets from
[run-state.md](../nsp-prompt-router/references/run-state.md). Read
[prediction.md](../nsp-prompt-router/references/prediction.md) for
active-phase uncertainty; child records are optional unless they add a distinct
hypothesis. Revise only dependencies invalidated by evidence.

## Evidence
Advance only after required acceptance and assurance have fresh proof; `Acceptance`
is reserved for final candidate qualification against the Task Contract. Keep the
three progress measures separate: PIV units locally validated, parent integration
obligations proven, and Success Criteria met for the current candidate. Required
independence/fresh-context assurance blocks advancement when unmet; preferred
reduction needs evidence/disclosure. Resume the current phase, exact criterion
and check IDs, validations, unresolved decisions, child dispositions, and next
command. Verify candidate identity before using prior evidence. The deterministic
CLI validates state; the agent owns judgment.

## Boundaries
No completion with failed gates, partial queues, or unresolved material
decisions. Keep one compact bot state and evidence references, not parallel
mandatory prose logs. Unattended continuation cannot supply missing human or
external authorization, authorize destructive Git operations, or imply merge,
push, or deploy rights. Without actual host continuation/event capability,
produce a durable bounded handoff and do not claim background execution. Do not
add a scheduler, polling daemon, external queue, or second orchestration ledger.
Do not repeat Genesis for unchanged contracts or classify small work as EPIC by
time/file count.
