---
name: nsp-build-bezalel
description: Orchestrates implementation of an accepted bounded objective or Work Package with right-sized PIV, ATDD, verification-before-claim, and adaptive test-first discipline. Use when a user asks to implement, build, modify, add, integrate, or safely change code or docs from an accepted scope. Do not use for vague planning, defect diagnosis without reproduction, PR review, or routine diff alignment.
---

# Build Bezalel

## Outcome
Implement the accepted bounded objective as one or more scoped PIV units and
prove their declared local behavior. Start with the current Task Contract,
Success Criterion and parent-check references, context receipt, and path-local
safety. Resume them without rerouting or repeating Genesis. A local PASS is
evidence for its claim; it does not close a root criterion or final Acceptance.

## Workflow
Read [execution.md](../nsp-prompt-router/references/execution.md) for behavioral
implementation: Plan one observable behavior, Implement its vertical slice, then
Validate before the next. For a nontrivial boundary, inspect the real entrypoint,
representative caller, state owner, downstream consumer, and cleanup/error path;
record the invariant, caller shape, ownership, lifecycle, and compatibility.
Capture regression/characterization first for risky existing behavior. Apply the
Minimum Code Gate before adding code, checking existing owners,
platform/runtime capabilities, and installed dependencies before new machinery.
Mechanical or documentation edits need proportionate checks, not
implementation-shaped tests.

Name the claim and observable surface for each local Validation Check. Use the
real changed function, module, CLI, or controlled artifact; seed and select the
intended instance when UI/CLI work is involved. Compare failing baseline behavior
for fixes and matched data, configuration, environment, and measurement
boundaries for storage/performance claims. Keep L0-L2 proof local; assign L3/L4
integration or system proof to the existing parent owner. After a local PASS,
retain sufficient check evidence before any success-boundary compaction of
eligible diagnostics or scratch. Bounded resume and no-progress limits follow
[run-state.md](../nsp-prompt-router/references/run-state.md).

DIRECT uses one action and proof. Use [agent workflow](../nsp-agent-workflow/SKILL.md) only for dispatch, handoff, resumption, or workstream integration; [epic execution](../nsp-epic-execution/SKILL.md) only for EPIC. An isolated [prototype](../nsp-prototype/SKILL.md) may resolve material technical uncertainty before production changes.

## Evidence
Record the changed behavior, exact claim, fresh command/result, input or candidate
identity, evidence path, parent obligation, and residual risk. Record material
mechanism decisions in the existing plan, prediction, run, or receipt with the
reason, evidence, scope, result, and superseded decision; do not add a parallel
ledger. The deterministic CLI validates records; the agent owns design and
semantic correctness. Incomplete observations are BLOCKED or unknown, never
PASS.

## Boundaries
Stay within the contract. Preserve safety, accessibility, public behavior,
recoverability, and required validation. Do not use a fake implementation, stale
artifact, path existence, green build, or self-authored receipt as behavioral
proof. Do not relabel a full journey as L2 or treat local completion as root
Acceptance. High-risk PIV work may receive a focused challenge to its invariant
or observation method; cheap mechanical units do not need a panel and existing
Review remains the final change-review owner. No provider, model, capsule, Ralph,
or prediction placeholder is mandatory for a clear local change. Failed Acceptance
prevents completion.
