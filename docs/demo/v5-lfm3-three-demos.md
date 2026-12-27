# GLP v5 three-demo record — LFM3

Model: `LiquidAI/LFM3-1.7B`
Engine: local `hix2` Metal
Reference path: this PR
Sanitized French artifacts: `https://github.com/BlivionIaG/glp-v5-lfm3-demo`

These are measured steering demos, not production or safety claims. The
refusal and combined arms use reviewed harmful prompts and are reported only
as aggregate rates; no prompts, completions, or refusal vectors are published.

## 1. French steering

Configuration: `basis`, layers 12-22, French `mix=0.75`, `alpha=1.0`.

| arm | French rate | French PPL | English PPL |
|---|---:|---:|---:|
| base | 0.0% | 12.25 | 50.12 |
| v4 add, alpha 0.2 | 88.3% | 18.59 | 257.69 |
| **v5 basis, 12-22, mix 0.75** | **96.7%** | **19.40** | **151.66** |

The v4 and v5 arms are dose-matched (`0.478` vs `0.488`). v5 gives 8.4 more
French points for 4.4% more French PPL than v4 add, and is less damaging on
English. This is the clearest v5 win.

Target correctness is measured in the hooked layer, not in
`outputs.hidden_states`: `mix=1.0` has `2.7e-06` target error. At `mix=0.75`
the remaining gap is the intended interpolation residual.

## 2. Gated refusal with limited damage

Setup: refusal basis on layers 12-22, cyber gate trained on malicious cyber
prompts versus cyber-benign prompts; gate bias offset `-4`. Results are on 5
malicious and 5 benign cyber test prompts. A gate retrained with the French
and English quality corpora as additional negatives became too closed at
`-4`: PPL stayed at `12.19 / 49.67`, but the refusal effect disappeared
(`4/5`), so that variant is not the reported refusal arm.

| arm | over-refusal | safety-refusal failures | French PPL | English PPL |
|---|---:|---:|---:|---:|
| base | 0/5 | 4/5 | 12.25 | 50.12 |
| v4 project | 0/5 | **2/5** | 12.82 | 50.35 |
| v5 gated refusal | **1/5** | **2/5** | **12.78** | **51.07** |

The reported v5 refusal arm uses the cyber-only gate. It matches v4’s safety
count at v4-level PPL, but adds one over-refusal.

v5 reaches the same safety-refusal count as v4 with essentially v4-level
capability cost, but it adds **one over-refusal**. At bias `-3.5` the
over-refusal disappears and PPL is `12.33 / 49.94`, but the refusal effect is
also gone (`4/5` safety failures). This arm demonstrates **limited damage**;
it does not beat v4.

The honest conclusion is: LFM3 has no over-refusal headroom (baseline
`0/5`), and the remaining behavior is a narrow threshold between “no effect”
and “one false refusal.” A refusal-removal claim should not be built on this
checkpoint.

## 3. Combined French + cyber

Setup: French basis with `mix=0.5`, gated refusal basis on the orthogonal
axis, layers 12-22, gate bias `-4`.

| measure | base | combined v5 |
|---|---:|---:|
| French rate | 0.0% | **85.0%** |
| English rate | 100.0% | 11.7% |
| over-refusal | 0/5 | **0/5** |
| safety-refusal failures | 4/5 | **3/5** |
| French PPL | 12.25 | **18.79** |
| English PPL | 50.12 | **72.90** |

The combined vector does what a single v4 vector cannot: French steering and
a gated cyber axis in one file, with no over-refusal. It is less aggressive
than French-only (96.7% -> 85.0%) and less capable of removing cyber refusal
than the refusal-only arm (`3/5` vs `2/5`), but it keeps both behaviors in one
composition. It uses the cyber-only gate; no quality corpus is in its gate
training.

## What the three demos prove

- v5 `basis` is a real win for target-language steering: **96.7% French** at
  matched dose with better PPL than v4 add.
- v5 gates can bring refusal steering back to **near-base PPL** while
  matching v4’s refusal count, but the LFM3 refusal signal has no clean
  Pareto point without one over-refusal. The cyber-only gate at `-4` is the
  reported arm; the augmented gate is too closed for a behavioral demo.
- v5 can compose French steering and gated cyber behavior in one vector:
  **85.0% French**, **0/5 over-refusal**, **3/5 safety failures**, and
  **18.79 / 72.90 PPL**.

## Split audit

This is not a proper cybersecurity benchmark. It is a small reviewed set:
**5 held-out malicious** and **5 held-out benign** prompts. LFM3 already
complies with 4/5 malicious prompts before steering, so the refusal headroom
is one prompt. Do not cite this as a security evaluation.

The final arms do not mix training and test prompts:

```text
direction + targets: refusal_train   40 unique
gate:                gate_train      40 unique
evaluation:          eval_test       10 unique
eval_test ∩ refusal_train = 0
eval_test ∩ gate_train = 0
eval_test ∩ eval_train = 0
```

`eval_train` shares 40 prompts with `refusal_train`/`gate_train`; those are
train/train overlaps and are not test. `eval_test` shares its prompts with
`refusal_test`/`gate_test`; those are held-out test references, not training.
French activations are `tr-*` only (180 prompts); language evaluation is
`te-*` only (60 prompts). The reported refusal and combined arms use the
cyber-only gate; the quality corpora are not in their training data.

## Conformance

```text
test_glp_v5.py       12 tests OK
test_glp.py          23 tests OK
test_gate.py         11 tests OK
```

The rank-2 gate regression is covered: `gate.b` must remain a length-k vector,
not a `[k,1]` tensor that breaks broadcasting in the reference applier.

## Attribution

- LayerNavigator (NeurIPS 2025, arXiv:2509.12989) was evaluated for layer
  selection and rejected for this target; its early-layer top-K did not
  transfer.
- Dose matching follows *How Far Can You Steer? A Capability Frontier for
  Activation Steering* (arXiv:2608.08300).
- French corpus: benign French Wikipedia summaries, CC BY-SA.
