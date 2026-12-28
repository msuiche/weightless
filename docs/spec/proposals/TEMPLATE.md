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

# GLP-0000: Short descriptive title

## Summary

State the proposed behavior in a few precise sentences.

## Motivation

Describe the observed problem, affected readers/writers/artifacts, and why the
existing specification cannot express the required behavior.

## Specification

Define syntax and semantics completely enough for independent implementations.
Include exact formulas, operation order, defaults, valid ranges, tensor shapes,
dtypes, layer/token/stream indexing, error behavior, and request state. Update
hashing, cache identity, and validation obligations when applicable.

Use **must**, **must not**, **should**, and **may** for normative requirements.
The merged `docs/spec/GLP.md` is canonical after acceptance; keep this section
synchronized with it. Instead of duplicating the candidate, an immutable
commit-pinned `docs/spec/GLP.md` URL may carry the complete normative text; a
mutable PR or branch alone is not sufficient.

## Rationale

Explain design choices, alternatives considered, tradeoffs, objections, and
why rejected alternatives do not meet the requirements.

## Backwards Compatibility

State how old files behave, which existing readers must reject new files, and
how writers migrate. Optional no-op defaults still require explanation.

## Security Considerations

Cover malformed inputs, fail-closed behavior, cache isolation, request/reset
state, prompt/tool-output trust boundaries, and relevant privacy or abuse
considerations.

## Conformance Cases

Provide numerical input/output cases and invalid cases. Include alpha zero,
rank and layer boundaries, multi-copy streams, prompt/decode/chunk boundaries,
cache separation, and unsupported combinations where applicable.

| Case | Input | Required result |
|---|---|---|
| Minimal valid | Define exact tensors and metadata | Define exact output |
| Invalid | Define the violated rule | Reject before steering |

## Evaluation Plan

Separate numerical conformance from behavioral evaluation. Name the model and
immutable revision, engines, execution modes, hardware, controls, suites,
dose/layer-span ladder, sampling, raw-output retention, scorer, and limitations.
Label unrun work as planned.

## Reference Implementation

Link pinned implementations and tests. If none exists, give the concrete
implementation plan and leave the proposal below Final.

## Revision History

- YYYY-MM-DD: Initial Draft.
