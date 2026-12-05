---
name: nsp-maintain-steward
description: Keeps changed code, context, Domain Language, and Context-to-Code Bridge artifacts aligned through diff-scoped hygiene before handoff. Use when a task is complete and the current diff needs alignment, before or during PR preparation, after docs or code changes, or when a user asks to reconcile drift or run a maintain pass. Do not use for full-repository adoption, isolated code repair, bridge-only promotion, or merge verdicts.
---

# Maintain Steward

## Outcome
Align changed code, context, Domain Language, and CCB before handoff. Reuse the
accepted Task Contract, verified integration base, and current PIV evidence;
resume the current queue. Local PIV validation, parent integration proof, Success
Criteria, Acceptance, and Review remain separate dispositions.

## Workflow
1. Run `_nsp hygiene maintain --target <repo> --base <verified-base>`. Add
   `--working-tree` when the requested review includes current uncommitted edits;
   the default committed comparison omits them. Inspect enabled phases, direct
   changed paths, related context, and gaps. Deterministic candidates guide
   inspection, not semantic proof.
2. Account for each direct changed path once per enabled phase. Related paths are
   context, not per-file items. When an enabled phase has related targets but no
   direct targets, perform one bounded semantic review over the complete related
   set and record that phase-level obligation; do not mark it skipped solely
   because it has no direct path. `maintain next` supplies the full target set;
   record it with `--related-only`. A skip requires evidence. Inventory-only
   exclusions `tests/**`, `.nsp/skills/**`, and `README.md` do not create worker
   items. Record justified not-applicable
   decisions without hiding missing coverage. For a nontrivial changed boundary,
   inspect its actual entrypoint, representative caller, state owner, downstream
   consumer, and cleanup/error path, then apply the Minimum Code Gate.
3. Execute enabled code, context, then CCB work through their workers. Read
   [context-model.md](../nsp-prompt-router/references/context-model.md) when
   coverage changes; check the feature, technical, persona, guidance, and CCB
   delta matrix. Preserve target-owned material and evidence for durable claims.
   Promote a proven recurring defect into the smallest lasting defense: a
   regression test, type/schema constraint, shared helper, or precise durable
   guidance. Do not add an automatic policy rewrite or a new journal.
4. Continue until every item is validated or explicitly blocked. Recheck scoped
   PIV claims with fresh evidence, and keep any L3/L4 parent obligation open.
   Read [run-state.md](../nsp-prompt-router/references/run-state.md) for
   real queue continuation, bounded resume, and no-progress limits, and
   [prediction.md](../nsp-prompt-router/references/prediction.md)
   only for material activated hypotheses. Preserve required retained evidence
   before success-boundary compaction; do not treat cleanup as Acceptance.

## Evidence
Record proof-of-read, queue status, skips, deviations, scoped PIV claims and
levels, parent obligations, direct observations, decision provenance, and fresh
required validation. Re-run maintain for status 0 and `maintain_ready`. Required
Acceptance/assurance failures block readiness; preferred reduction is disclosed.
Run-scoped evidence is canonical; latest paths are compatibility pointers. The
deterministic CLI checks reports, while the agent owns alignment and semantic
judgment.

## Boundaries
A partial queue is interim work, never completion or review approval. Do not
expand maintenance into adoption, promote guessed links, borrow another run's
proof, close a run for one worker, relabel a full journey as L2, or treat local
PIV completion as final Acceptance. Existing Review remains the final change-
review owner. No human report is needed for each bot transition.
