# Prediction inside PIV

Acceptance defines the destination; prediction describes the mechanism and its
falsifiers. The agent selects `none | compact | expanded` during Plan. A
prediction supports a scoped PIV decision; it does not replace a parent check,
root Success Criterion, or final Acceptance, and does not claim any of those
are closed.

- DIRECT and clear low-risk mechanical BOUNDED work use `none`, with no placeholder.
- Uncertain, risky, high-impact, or costly-to-reverse BOUNDED work uses `compact`.
- Use `expanded` only when alternatives or diagnostic probes improve the decision.
- WORKSTREAM records package invariants plus selected child/integration predictions.
  EPIC records the active phase prediction; do not require one for every PIV.

Reassess at phase boundaries and after a counterexample. A prior counterexample
requires reassessment before selecting `none` again.

An activated contract records mechanism, expected observations, blast radius,
material invariants, falsifiers, and mismatch response. Optional experiments must
be bounded and decision-relevant; stop when the decision is resolved.

## Safety propositions and direct real-artifact observations

For a risky shared boundary, state each material safety proposition and bind the
smallest real-code probe that could falsify it. Inspect the actual changed
function, module, CLI, or controlled live component. A fake reimplementation,
path existence, green build, stale screenshot, mtime, self-authored receipt, or
worker report cannot establish behavioral proof. A focused real-artifact L2
Component / Seam observation can complete a bounded PIV when it covers the
claim; a broader user journey remains an L3 Integration or L4 System obligation
of the existing parent owner.

For a bug or regression, compare the failing baseline with the corrected behavior.
For storage or performance claims, use a matched comparison with the same data,
configuration, environment, and measurement boundaries. For new behavior without
a historical baseline, specify the observable result instead of inventing a
comparison. Incomplete or unbound observations are `BLOCKED` or unknown, never
`PASS`.

Record compact decision provenance and local learning—the chosen mechanism,
reason, supporting evidence, affected scope, result, and superseded decision—in
the existing Plan, Prediction, Run, or Result Receipt. Keep this provenance
concise; do not create a second ledger, transcript journal, or one prediction
record for every tool call. A counterexample or scope discovery reopens only
affected decisions and descendants.

During Validate compare actual observations with the activated contract and
record exactly one agent-owned Prediction Result classifier:

| Classifier | Required action |
|---|---|
| `expected-match` | Record supporting observations. |
| `benign-deviation` | Explain the difference and prove unchanged scope, material invariants, and a still-usable hypothesis. |
| `scope-discovery` | Update affected plan/context/claims/validation before continuing. |
| `counterexample` | Stop the affected slice, revise or abandon the hypothesis, and replan. |
| `invalid-validation` | Repair the validation method and rerun it. |

The last three reopen affected discovery evidence and decisions. Do not restart
unrelated phases. Missing/unclassified results, material contradictions, or
pending mismatch actions block PIV, phase, maintain, and PR readiness. Relabeling
a mismatch without evidence cannot satisfy a gate.

High-risk PIV work may request a focused challenge to its crucial invariant or
observation method before closure when the required capability exists. The
challenger inspects the actual candidate artifact and Task Contract. Cheap
mechanical units do not require a panel; required assurance cannot be waived and
unavailable preferred assurance is disclosed. Cross-model diversity is optional
unless the Task Contract requires it; role labels alone never establish
independence. Existing Review remains the final change-review owner.

Resume from accepted hypothesis, mode, mismatch status, unresolved contradictions,
next action, and evidence references. Do not copy transcripts or create prediction
records for `none`. The CLI checks form, budgets, provenance, and lifecycle only.
Reuse Predictive PIV mismatch classes for no-progress routing rather than a
competing taxonomy. Evidence sufficiency, success-boundary compaction, bounded
resume, and retry limits follow [execution.md](execution.md) and
[run-state.md](run-state.md).
