# Continuation and delegation

Read only when work needs run coordination, dispatch, or resumption. Reuse the
existing compatible run and the scope-authorized `Task Contract` revision; do
not create another run merely because another prompt arrived. Check conflicts
with `_nsp run list --target <repo>`.
Claim affected paths before edits, heartbeat long claims, and release only your
claims at handoff. Never accept another run's receipt as this run's result or
complete its queue items. Reuse validation evidence only with verified dependency
identities and originating provenance; shared logs can serve multiple gates.

Use `Success Criteria` for requirements, `Validation Check` for scoped evidence,
and `Transition gate` for an owned lifecycle condition. Reserve `Acceptance` for
the existing final qualification of a candidate against the authorized Task
Contract. Existing `acceptanceGates` and `acceptanceResults` fields remain strict
v1 compatibility names; their names do not turn a child result into Acceptance.

The original primary remains `EPIC_OWNER`. A delegated child receives a complete
`NSP_ENTRY_MODE: delegated` envelope with `ROUTING_STATUS: complete`, objective,
scope, exclusions, required context, expected output, task type, and epic owner.
Validate against `contracts/delegation-envelope.schema.json`. An invalid envelope
returns to the parent; it never triggers broad routing. Children use envelope-only
context, cannot initiate an epic, and return bounded evidence. Delegate only when
authorized and the slice can run independently. Fresh critique can improve
assurance, but do not claim independence without evidence.

Every delegated unit has a bounded delegated goal, an explicit write boundary,
exact `successCriterionRefs` and `validationCheckRefs` (or the exact existing
compatibility gate identities), locally accessible required context, a check
recipe, prohibited actions, a return shape, and the parent's inherited
retry/resource policy. A dependency relays the outputs its child needs; listing a
predecessor ID alone is not a handoff. Before dispatch, the receiving harness
must be able to resolve the referenced context. Missing context blocks dispatch;
it does not authorize broad discovery or guessing. Inline only execution-critical
constraints when a reference cannot be reached.

Pilot one representative risky unit and its local proof before scaling a repeated
dispatch pattern. That pilot is evidence for the pattern, not a mandatory
whole-product golden path.

Use one effective writer per mutable scope. Bound dispatch and in-flight work to
actual harness and resource capacity, and pause new dispatch when a broken shared
prerequisite would make every new worker fail. Consume completions through the
existing receipts at safe coordination points and deduplicate event/attempt
identity. Reconcile generation, claim, run, Task Contract revision, and candidate
identity before applying a result; stale, replaced, or late output cannot
overwrite newer work. Every child receives a terminal disposition or an
explicitly unresolved disposition. Missing output is not success, and retry or
resource counters continue across replacements and sessions.

Inspect worker liveness read-only from existing evidence. Resuming a worker is
not a status probe. Continue ready independent units, not blocked descendants,
and verify a result before integrating it.

## Bounded resume and no-progress limits

Resume and status are read-only projections over the active frontier: contract
identity and revision, phase or capsule, ready and blocked units, latest
applicable Validation Checks, blockers, retry state, required parent proof, and
the next action. Prefer a continuation envelope at or under 8 KiB UTF-8 with a
16 KiB default maximum; expand by reference rather than replaying completed
history or raw logs. Never hide blocker existence or count when paginating.
Read-only resume does not create runs, persist receipts, generate large reports,
or trigger cleanup.

Persist retry budgets across resumption and subdivision. Fingerprint failures by
unit, Success Criterion and Validation Check refs, candidate or input identity,
validator or fixture identity, failure class, and normalized signature. Exclude
timestamps, commit hashes, wording, plan titles, and display-name changes as
progress. Defaults: two consecutive materially equivalent failures without a new
verified observation require replanning before another automatic retry; three
unsuccessful automatic implementation attempts require parent-owner review.
Route product defects, invalid validation, environment dependency, material
ambiguity, and scope discovery to the existing Build, Debug, or Plan owner.
Continue independent ready units; blocked dependents remain blocked.

After local unit success, preserve sufficient retained evidence before
success-boundary compaction of eligible diagnostics and scratch. Compaction is
not whole-run cleanup and never overrides required references, pins, unresolved
failures, or active ownership. Explicit project cleanup remains a separate
authorized operation.

Keep run evidence under `.nsp/artifacts/runs/<runId>/`. Ralph continuation remains
under `.nsp/artifacts/tmp/ralph/<id>/`; `.docs/roadmap/**` is never in-flight state.
Use the existing supported compact record format. Keep one canonical bot state
and small references; human-readable views are optional projections. Preserve v1
read compatibility. Do not hand-migrate persistent formats or Task Contracts.

Accepted work contracts are immutable (compatibility wording for an authorized
`Task Contract` revision). Resume existing `Work Package`s and `Work Capsule`s
and update only authorized progress/results. Capsule completion is distinct from run closure. Shared evidence is valid only when all required ownership, input
identity, provenance, and applicable Validation Check or Acceptance conditions
hold. Do not close an entire run for one completed child or release another
agent's claim.

Rehydrate the current phase, contract IDs, claims, latest validations, unresolved
decisions, and next exact command. Verify relevant inputs before relying on prior
evidence. Revise only invalidated dependencies. Fully elaborate only the active
phase; future phase objectives remain coarse. In-flight failed checks, claims,
and blockers are evidence, not disposable prose.

Runtime owns run `STATE.json`. Never replace it with an epic summary. Use `_nsp run closeout` after satisfying claims and gates; Ralph completion alone cannot close a run.

Unattended continuation uses only actual host continuation or event capabilities.
It never supplies missing human or external authorization, authorizes destructive
Git operations, or implies merge, push, or deploy rights. Without those host
capabilities, emit a durable bounded handoff and do not claim that background work
is running. Do not add a scheduler, polling daemon, external queue, second
orchestration stack, or second ledger. Use capability-based realization when
dispatch is needed; no workflow depends on a provider brand, model, or mandatory
`nsp-agent` runtime. The deterministic CLI does not execute semantic reasoning.

Clear `DIRECT` work remains action plus proof with no Work Capsule, Work Package,
Ralph record, or other coordination record. Add coordination only when the
authorized work actually needs dispatch, handoff, or resumption.
