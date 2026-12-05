---
name: nsp-debug-watchman
description: Reproduces, diagnoses, minimally repairs, and verifies software defects with falsifiable hypotheses and fresh regression evidence. Use when a user reports a failing test, bug, regression, crash, incorrect behavior, flaky result, or performance or reliability defect and wants root-cause proof. Do not use for new feature implementation, vague planning, or final PR review.
---

# Debug Watchman

## Outcome
Reproduce the defect, identify its cause, repair it within scope, and prove the
original failure is gone with a fresh, scoped observation. Keep the PIV-local
result separate from parent integration or final Acceptance.

## Workflow
1. Start with the observed failure, bounded environment, current receipt, expected
   behavior, and candidate identity. Preserve the smallest useful failing input
   and command. For a nontrivial boundary, inspect the actual entrypoint,
   representative caller, state owner, downstream consumer, and cleanup/error
   path before choosing a repair.
2. Form falsifiable hypotheses and state the invariant or safety proposition each
   one protects. Inspect relevant paths and bind the smallest real-code probe
   capable of falsifying it. Instrument or use an isolated
   [prototype](../nsp-prototype/SKILL.md) when a cheap probe distinguishes causes.
   Unreproduced behavior remains uncertain.
3. Read [execution.md](../nsp-prompt-router/references/execution.md), apply the
   Minimum Code Gate, and capture a meaningful regression before repair. Change
   one mechanism, then rerun the original case plus affected checks against the
   real changed function/module/CLI or controlled live artifact. Compare baseline
   and corrected behavior; for storage/performance defects, match data,
   configuration, environment, and measurement boundaries. Iterate vertically for
   further necessary slices.

## Evidence
Return root cause, reproduction, baseline/corrected observations, local Validation
Check result, parent-level obligations, decision provenance, and remaining
uncertainty. Record the chosen mechanism, reason, supporting evidence, affected
scope, result, and superseded decision in the existing plan, prediction, run, or
receipt. The deterministic CLI checks records; diagnosis remains agent-owned.
Read [prediction.md](../nsp-prompt-router/references/prediction.md) only for
material uncertainty and [run-state.md](../nsp-prompt-router/references/run-state.md)
only for continuation/dispatch.

## Boundaries
No speculative patch presented as proven, unrelated cleanup, generic validation
cache, fake artifact, stale screenshot, or completion while the failure persists.
Do not relabel a full journey as L2; L3/L4 proof remains parent-owned. Incomplete
observations are BLOCKED or unknown, never PASS. For high-risk work, request a
focused challenge to the invariant or observation method when the capability
exists; existing Review remains final change-review owner. Resume the existing
scope/evidence instead of rebuilding the plan each turn. Honor no-progress
limits and retain failure evidence before any compaction.
