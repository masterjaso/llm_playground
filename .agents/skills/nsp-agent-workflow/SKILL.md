---
name: nsp-agent-workflow
description: Coordinates bounded and workstream execution with resumable Work Capsules or Packages, PIV loops, ATDD gates, Ralph state, and handoff evidence. Use when work spans multiple prompts, needs Success Criteria gates, fresh-context handoffs, resumability, or workstream orchestration. Do not use for simple DIRECT tasks, persona routing, domain-specific hygiene, or deterministic validation.
user-invocable: false
---

# Agent workflow

## Outcome
Coordinate an authorized `Task Contract` objective when dispatch, handoff,
resumption, or multiple outcomes require it. DIRECT needs no workflow record;
action plus proof is sufficient. `BOUNDED` adds a `Work Capsule` when useful;
`WORKSTREAM` adds a `Work Package` and integration obligations; `EPIC` uses its
owner skill. Do not add a scheduler or a second coordination ledger.

## Workflow
Read [execution.md](../nsp-prompt-router/references/execution.md) for vertical Plan, Implement, Validate and [run-state.md](../nsp-prompt-router/references/run-state.md)
for claims, delegation, and continuation. Reuse the active run and immutable
authorized `Task Contract` revision. When coordination is needed, reuse
existing Ralph at `.nsp/artifacts/tmp/ralph/<id>/`; human reports are optional
projections of compact state. Ralph, when needed, lives under that managed path.

Set observable ATDD acceptance before risky behavior changes, implement a slice, and run focused feedback before the next. For each delegated unit, bind one
bounded goal to its write boundary, exact Success Criterion and Validation Check
references, accessible context, check recipe, prohibited actions, return shape,
and inherited retry/resource policy. Relay dependency outputs needed by the next
unit; a predecessor ID alone is not sufficient context. Confirm that the
receiving harness can access every referenced input before bounded dispatch.

Use one effective writer per mutable scope and bound concurrency/in-flight work
to actual capabilities. At safe coordination points, consume existing Result
Receipts, deduplicate event/attempt identity, and reconcile generation, claim,
contract revision, and candidate identity before integrating a result. Keep a
terminal or explicitly unresolved disposition for every child; stale or late
output cannot overwrite the current generation. Inspect worker liveness
read-only, and never resume a worker merely to probe status. Continue ready
independent units while blocked descendants wait. Existing no-progress and
inherited retry/resource budgets continue across replacements and sessions.
Bounded resume prefers an 8 KiB continuation envelope (16 KiB default maximum)
and never hides blockers. After local unit success, retain sufficient Validation
Check evidence before success-boundary compaction of eligible diagnostics.

Realize roles from available harness capabilities. Preserve required independence/fresh-context assurance; assurance failures block readiness when unmet; disclose reductions only when preferred.
Read [prediction.md](../nsp-prompt-router/references/prediction.md) for uncertain
mechanisms, without empty records for known work.

## Evidence
Return Result Receipts, Validation Check commands/results, parent-check evidence,
unresolved decisions, next action, and ownership references. Verify relevant
inputs and candidate identity before reusing evidence. A child result or receipt
is locally recorded evidence; it is not final `Acceptance`. Capsule completion is
not whole-run closure. The deterministic CLI validates records/lifecycle;
semantic judgment remains agent-owned.

## Boundaries
Never close another run, borrow foreign evidence, mutate an authorized Task
Contract, or claim independence from role labels. Original `EPIC_OWNER` remains
primary. Valid delegated envelopes skip broad routing and Genesis. Unattended
permission cannot supply missing human/external authorization or grant
destructive Git, merge, push, or deploy rights. Without actual host continuation
capability, return a durable bounded handoff and do not claim background work is
running. No mandatory `nsp-agent` runtime, provider, model, scheduler, polling
daemon, external queue, or redundant narrative logs.
