---
name: nsp-review-discernment
description: Performs exhaustive evidence-backed review of a pull request, merge request, patch, commit range, or changed-file set across correctness, security, tests, hygiene, knowledge, and release readiness. Use when a user asks for PR review, code review, merge review, release-readiness assessment, or severity-ranked findings. Do not use for implementing fixes, planning a feature, or replacing Maintain's diff-alignment pass.
---

# Review Discernment

## Outcome
Give an evidence-backed verdict over the entire change set across correctness,
security, tests, hygiene, knowledge, and release readiness. Treat each PIV result
as scoped evidence and keep parent integration, final Acceptance, and Review
dispositions distinct.

## Workflow
1. Resolve the integration base with `review-manifest resolve-base` before
   PR/range review. Prior-commit fallback is only for an explicitly requested
   single commit. Inventory every changed file, including tests, with exhaustive
   review-manifest accounting.
2. Run [Maintain](../nsp-maintain-steward/SKILL.md), finish its enabled
   direct-path queue, and inspect proof-of-read. For each nontrivial boundary,
   inspect the actual entrypoint, representative caller, state owner, downstream
   consumer, and cleanup/error behavior. Apply the Minimum Code Gate and review
   whether an existing owner or focused seam is sufficient.
3. Review every PIV proof against its declared claim, Validation Level, owner,
   candidate/input identity, and observable surface. Accept direct proof only
   when it invokes the real changed function/module/CLI or controlled live
   artifact. For fixes and storage/performance claims, require a failing baseline
   or matched data, configuration, environment, and measurement boundaries.
   Reject paths, green builds, stale screenshots, self-authored receipts, and
   worker reports as behavioral proof. Keep L3/L4 obligations parent-owned.
4. Check required commands, decision provenance, and evidence freshness. Required
   independence/fresh-context assurance blocks approval when absent; preferred
   reduction is disclosed. Do not claim independence without bounded evidence. If
   prediction is active, read [prediction.md](../nsp-prompt-router/references/prediction.md)
   and assess classifier/action. For high-risk PIV work, perform or require a
   focused challenge to the crucial invariant or observation method when the
   capability exists.
5. Large diffs increase the queue, not reduce coverage. Read
   [run-state.md](../nsp-prompt-router/references/run-state.md) for
   resumption and no-progress context and
   [review-output.md](../nsp-prompt-router/references/review-output.md)
   for a requested full human report. Local Validation Check PASS is not
   Acceptance; keep Success Criteria evaluation separate from Review approval.

## Evidence
Approval requires `maintain_ready`, `reviewComplete`, `unreviewedFileCount: 0`,
required validation, and supported file-level conclusions. Missing proof-of-read
or blocking findings prevent approval. Cite precise paths/lines, candidate/input
identity, Validation Level and owner, direct observation, practical impact, and
any unresolved parent obligation. Record material decisions in existing review,
plan, prediction, run, or receipt records; do not create a second review ledger.
The deterministic CLI validates records; the agent supplies the verdict.

## Boundaries
No invented findings to fill categories, incomplete-queue approval, narrative
substituted for checks, or treating review as merge permission. Do not duplicate
full final Review inside every PIV, relabel a full journey as L2, or treat local
completion as final Acceptance. Label interim coverage. Existing Review remains
the final change-review owner; bot state uses records/references and human
reports explain findings and limits.
