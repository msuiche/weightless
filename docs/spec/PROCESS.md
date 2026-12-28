# GLP specification process

The normative contract lives in [GLP.md](GLP.md). A proposal explains and
reviews a change; the proposal registry tracks its state. The root
[CHANGELOG.md](../../CHANGELOG.md) records what landed. The compatibility
matrix records what implementations actually support.

These are different facts. An accepted specification is not an implemented
engine, and a conformant vector is not a recommended vector for a model.

## Names and numbers

| Name | Meaning |
|---|---|
| `GLP-0006` | Permanent proposal identifier. Never reused. |
| `glp.spec_version = 6` | Normative file and reader behavior. Assigned to a Core proposal when accepted. |
| GGUF version | Container encoding. Independent of GLP behavior. |
| GLP-49 on a model card | Vector layer coverage, not a specification version. |
| Root `VERSION` | Weightless package release. Independent of the specification. |

A proposal number belongs to the design document. A specification version
belongs to accepted normative behavior. Do not use them interchangeably.

## Proposal types

- **Core:** changes valid GLP files, projection/application semantics,
  reader/writer obligations, hashing, caching, or fail-closed behavior.
- **Process:** changes this process or another repository convention without
  changing GLP files or conformant implementations.
- **Informational:** records research or guidance without normative reader or
  writer obligations.

Only a Core proposal can advance `glp.spec_version`.

## Lifecycle

| Status | Meaning | Exit condition |
|---|---|---|
| **Draft** | Design is under active discussion and may change. | Complete proposal and review request; Core also needs a normative diff. |
| **Review** | Design is complete enough for interoperability review. | No unresolved correctness, compatibility, or security blocker. |
| **Last Call** | Core only: final comment window, at least seven calendar days, with `last_call_deadline` recorded. | No new normative objections; maintainer accepts the specification PR. |
| **Accepted** | Core normative text and version history merged, or a Process/Informational proposal approved. | For Core, canonical conformance fixtures and implementation evidence are merged. Terminal for Process/Informational. |
| **Final** | Core only: the contract is implemented and exercised as described below. | Only errata and non-normative clarification afterward. |
| **Stagnant** | No substantive activity for six months before acceptance. | Return to Draft with a status PR. |
| **Withdrawn** | Author or maintainer withdrew the proposal. | New idea requires a new proposal number. |
| **Superseded** | Another accepted proposal replaces it. Link both records. | Terminal state. |

A normative change during Last Call returns the proposal to **Review** and
resets the comment window when it re-enters Last Call. Acceptance and Final
are separate transitions; do not mark a proposal Final because a document
merged. Process and Informational proposals move from Review directly to
Accepted when approved; Last Call and Final do not apply to them.

## Version assignment

The [proposal registry](proposals/README.md) reserves one provisional target
version per active Core proposal. A second proposal must use another target. It
may replace and withdraw the first proposal's target only before that target
has appeared in a public artifact or reached Last Call; afterward it must use
a fresh version. This prevents competing definitions of the same version.

A Core proposal advances `glp.spec_version` when it changes any of:

- valid metadata or tensor shapes and values;
- application order, layer/token/stream indexing, dtype, or reduction;
- defaults that a reader must implement;
- validation, rejection, hashing, or cache behavior;
- behavior of an existing conformant reader or writer.

An optional field whose default preserves old behavior still requires a new
version when readers must understand or validate it. Editorial corrections do
not advance the version when they change neither valid files nor conformant
behavior. If an alleged clarification changes behavior, it is normative and
requires a Core proposal.

Once a version has appeared in a public artifact or reached Last Call, do not
reuse it for different semantics, even if the proposal is withdrawn. Skipped
numbers are valid.

## Namespace and compatibility

Behavior-bearing metadata uses the canonical `glp.*` namespace. Tensor names
such as `direction.*`, `probe.*`, `gate.*`, and `mod.*` must be explicitly
defined by the applicable accepted specification. Other metadata namespaces
are not aliases. Do not add a `controlvector.*`, legacy, or convenience alias
as part of a compatibility change. Any exception requires an explicit Core
proposal, migration rationale, and version bump.

Unknown namespaces do not alter GLP behavior. Unknown behavior-bearing keys in
`glp.*` must not be silently reinterpreted. Readers fail on an unsupported
`glp.spec_version` and on any required behavior they cannot implement.

Backward compatibility is a design requirement, not permission to accept
multiple spellings of the same contract. Preserve old files through explicit
versioned defaults and migration rules.

## Required proposal format

Copy [TEMPLATE.md](proposals/TEMPLATE.md) to `proposals/GLP-XXXX.md`. Use the next unused
proposal number and add one registry row in the same PR. Keep one central idea
per proposal; stack a dependent proposal with `requires` rather than hiding a
second feature in it.

The YAML front matter requires:

```yaml
---
proposal: GLP-0000
title: Short descriptive title
status: Draft
type: Core
target_version: 0
requires: 4
requires_proposals: null
author: Name (@github)
created: YYYY-MM-DD
discussions_to: https://github.com/msuiche/weightless/issues/0
last_call_deadline: null
supersedes: null
---
```

Use `type: Process` or `Informational` with `target_version: null` when no
format version changes. `requires` lists accepted specification versions needed
to understand or implement the proposal, not every related proposal.
`requires_proposals` lists proposal IDs for dependencies that are not yet
accepted; it encodes stacking and merge order without treating an unaccepted
version as accepted. Use `null` when there is no dependency.

Every Core proposal includes these sections:

1. **Summary:** the behavior in a few precise sentences.
2. **Motivation:** the observed problem and why existing semantics cannot
   express it.
3. **Specification:** normative behavior with exact formulas, defaults,
   indexing, dtypes, stream reductions, ordering, and error behavior.
4. **Rationale:** alternatives considered, objections, and tradeoffs.
5. **Backwards Compatibility:** old-file behavior, migration, and which
   readers must reject the new file.
6. **Security Considerations:** cache isolation, request/reset state, malformed
   inputs, fail-closed behavior, and abuse or privacy implications where
   relevant.
7. **Conformance Cases:** numerical positive and negative cases, including
   boundary conditions and unsupported combinations.
8. **Evaluation Plan:** how a real implementation and artifact will be studied.
9. **Reference Implementation:** pinned code or a concrete implementation
   plan. A link is evidence, not a substitute for normative text.
10. **Revision History:** substantive design changes and unresolved dissent.

Use **must**, **must not**, **should**, and **may** for normative requirements.
Avoid a formula without an operation order, a default without its scope, or a
validation rule without its failure behavior.

The Specification section may incorporate the complete candidate from an
immutable, commit-pinned `docs/spec/GLP.md` URL instead of duplicating it. Name
that commit and link the relevant candidate directly; a mutable branch or PR
diff alone is not sufficient. After acceptance, the proposal retains the
pinned accepted revision while the living specification remains canonical.

## Review and acceptance

A Core proposal needs:

- a complete proposal and registry entry;
- a focused normative PR against `docs/spec/GLP.md`;
- review by at least one person other than the author;
- executable numerical conformance cases linked from a concrete test PR before
  acceptance;
- explicit backward-compatibility and cache/hash analysis;
- unresolved objections recorded rather than deleted;
- no unresolved correctness, security, or interoperability blocker.

The maintainer accepts the normative change and assigns its version. Merge
order follows `requires_proposals` for stacked proposals, while `requires`
records dependencies on already accepted versions. Merge the proposal
dependency first, then rebase dependent branches if it was squash-merged.

An implementation PR is not a substitute for specification review. An engine
that cannot implement a required case must reject the affected file until it
can.

## Final implementation bar

A Core proposal becomes Final when the repository has:

- a canonical reader and writer for the new format behavior;
- executable numerical fixtures covering the proposal's conformance cases;
- at least one real-model implementation tested with its intended execution
  mode, including compilation/CUDA graphs when claimed;
- negative tests proving unsupported files fail closed;
- `alpha = 0`, cache isolation, request/reset state, chunked prefill, and
  unsplit-scoring coverage where applicable;
- an updated compatibility matrix naming actual limits, not planned support.

Two independent implementations are preferred. One thoroughly tested
implementation is sufficient for Final; the matrix must not imply support in
the other.

## Evaluation and artifact recommendation

Numerical conformance and behavioral effectiveness are separate studies. A
reader can implement the math exactly while a particular direction or dose is
worse than the existing vector.

A behavioral report records:

- model repository and immutable revision, engine and commit, hardware,
  execution mode, quantization, sampling, seed policy, and output limit;
- artifact filename and SHA-256, hook, layers, stream convention, and dose;
- stock, existing recommended vector, orthogonal control where relevant, and
  candidate arms;
- an alpha/layer-span ladder when dose or coverage is part of the claim;
- task-specific suites, benign holdout, capability and tool-calling checks,
  termination/garbling, and thinking mode where supported;
- raw outputs, scorer version, sample sizes, and manual review of surprising
  classifier labels;
- nondeterminism, failed runs, limitations, and results that contradict the
  preferred outcome.

Report comparisons per suite. Do not average unlike tasks into one score or
claim a universal improvement from one model. Distinguish **measured**,
**inferred**, and **planned** statements. A specification proposal does not
need a superior steering artifact to be accepted, but an artifact needs this
evidence before becoming a serving recommendation.

## Specification and changelog updates

Every accepted Core proposal updates, in the same normative PR or its
acceptance PR:

1. the normative [GLP.md](GLP.md);
2. the GLP [version history](GLP.md#version-history), linking the proposal and
   specification PR;
3. the proposal registry and proposal status;
4. the root [CHANGELOG.md](../../CHANGELOG.md);
5. the compatibility matrix when implementation support changes.

The root changelog remains the only project changelog. It is date-based and
newest first. Use `Unreleased` while a change is under review, then place it in
the acceptance date section. Give a specification change a `GLP vN: title`
subsection with `Added`, `Changed`, `Fixed`, `Removed`, or `Security` entries
as applicable. Name new keys, defaults, migration/rejection behavior, and the
proposal/specification PR. Keep long benchmark tables in `BENCHMARK.md` or the
proposal and link them.

Editorial fixes do not receive a version-history row or a new format version.
Implementation releases get ordinary changelog entries and update the
compatibility matrix; they do not rewrite specification history.

## PR checklists

### Editorial

- No valid file, default, formula, validation, or runtime behavior changes.
- No `glp.spec_version` or version-history change.
- Links and examples still match the normative text.

### Core proposal

- Proposal, registry, normative diff, and changelog use the same title/version.
- Only the canonical `glp.*` namespace carries behavior-bearing metadata;
  tensor names are explicitly specified.
- Defaults, ordering, stream/token/layer indexing, hashing, caching, and
  rejection paths are explicit.
- Backward compatibility and alternatives are documented.
- Conformance and evaluation cases cover the claimed behavior.
- Measured results are separated from plans and interpretations.

### Implementation

- Claims only the versions, hooks, ranks, and execution modes actually tested.
- Positive and negative conformance cases pass.
- Compatibility matrix and changelog match the implementation limits.
- No specification behavior changes are hidden in the implementation PR.
