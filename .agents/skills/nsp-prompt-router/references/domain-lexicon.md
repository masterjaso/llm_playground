# NSP Domain Language

Use this compact reference when a question or work record uses an NSP-owned
framework term. This file is the self-contained framework vocabulary for
installed agents. An NSP repository's `.docs/domain/` pages can add optional,
evidence-backed elaboration when they are clearly NSP-owned; they never replace
or override the definitions here.

The installation relationship is:

```text
canonical template: src/templates/skill-catalog/references/domain-lexicon.md
installed framework authority: .agents/skills/nsp-prompt-router/references/domain-lexicon.md
optional NSP-owned elaboration: .docs/domain/<term>.md
```

These terms describe NSP's framework records and lifecycle. A target project's
business or product terminology keeps its local meaning when a word overlaps;
do not rename target concepts merely to match this framework vocabulary.

## Term map

| Term | NSP meaning | Keep it distinct from | Optional elaboration |
| --- | --- | --- | --- |
| **Task Contract** | The authoritative whole-task specification: outcome, Success Criteria, constraints, exclusions, authority, and required final proof. | Scope authorization, Work Package or Work Capsule coordination, and final Acceptance. | `.docs/domain/task-contract.md` when explicitly NSP-owned |
| **Success Criterion** | One required, observable property of the delivered outcome. | A Validation Check that supplies evidence, a Transition Gate that permits a transition, or Acceptance that evaluates the candidate. | `.docs/domain/success-criterion.md` when explicitly NSP-owned |
| **PIV unit** | One coherent bounded behavior implemented through Plan -> Implement -> Validate with sufficient local checks. | A PIV attempt, a file or assertion, a Work Capsule, or a whole-task requirement. | `.docs/domain/piv-unit.md` when explicitly NSP-owned |
| **PIV attempt** | One Plan -> Implement -> Validate pass for an existing PIV unit, preserving unit identity, lineage, and retry history. | The stable PIV unit, a Result Receipt, or a new orchestration ledger. | `.docs/domain/piv-attempt.md` when explicitly NSP-owned |
| **Validation Check** | A test, inspection, or controlled observation that produces evidence for a scoped claim. | A Success Criterion, its Validation Level, a Transition Gate, or whole-task Acceptance. | `.docs/domain/validation-check.md` when explicitly NSP-owned |
| **Validation Level** | The observed scope of a check: L0 Structural, L1 Unit, L2 Component / Seam, L3 Integration, or L4 System. | The check itself, a lifecycle Transition Gate, or the Acceptance process. | `.docs/domain/validation-level.md` when explicitly NSP-owned |
| **Transition Gate** | An owned condition combining required evidence, prerequisites, and authority to permit a lifecycle transition. | A requirement, command, receipt, scope authorization, or final Acceptance. | `.docs/domain/transition-gate.md` when explicitly NSP-owned |
| **Acceptance** | The existing independent process that qualifies a delivered candidate against the authorized Task Contract with fresh evidence. | Scope authorization, child completion, receipt recording, local validation, or Review. | `.docs/domain/acceptance.md` when explicitly NSP-owned |
| **Ralph** | The existing coordinator of ready work, dependencies, scoped replanning, and parent validation when coordination is needed. | A semantic node between a Success Criterion and PIV unit, a second work ledger, or root Acceptance. | `.docs/domain/ralph.md` when explicitly NSP-owned |

An optional elaboration is NSP-owned only when its `nsp:meta` block declares
the matching `id: domain.<term-slug>`, `kind: domain-term`, and `scope:
domain`. A missing, mismatched, or target-owned page is ignored; the meanings
in this reference remain complete and authoritative for installed work.

## Compatibility wording

Keep strict v1 wire names and persisted identities readable. In new
human-facing text, use the precise terms above:

- Use **Task Contract** plus **scope authorized for revision N** instead of
  using **Accepted Work Contract** for authorization.
- Use **Success Criteria** for requirements; reserve **Acceptance** for final
  candidate qualification.
- Use **Validation Check** for local evidence instead of **PIV acceptance
  check**.
- Use **Validation Level** for L0-L4 scope and **Transition Gate** for an
  owned lifecycle condition. **L4 System Acceptance** mixes those two ideas.
- Preserve `acceptanceGates` and `acceptanceResults` as compatibility fields;
  their names do not turn a child result or receipt into root Acceptance.

Progress reports keep three questions separate: which PIV units have local
evidence, which parent integration obligations are proven, and which Success
Criteria are met for the current candidate. A local PASS or recorded receipt
does not answer the final Acceptance question by itself.
