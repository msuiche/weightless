# GLP v5 demo: French steering on LFM3

This is the measured reference demo for the v5 `basis` mode. It is an
experiment, not a production or safety claim.

Public artifacts, vector, data, and raw result files:
`https://github.com/BlivionIaG/glp-v5-lfm3-demo`

## Result

Model: `LiquidAI/LFM3-1.7B`
Reference reader/applier: this PR
Engine: local `hix2` Metal

Configuration:

```text
mode   = basis
layers = 12..22
mix    = 0.75
alpha  = 1.0
```

| arm | French rate | French PPL | English PPL |
|---|---:|---:|---:|
| base | 0.0% | 12.25 | 50.12 |
| v4 add, alpha 0.2 | 88.3% | 18.59 (+51.7%) | 257.69 |
| **v5 basis, 12-22, mix 0.75** | **96.7%** | **19.40 (+58.3%)** | **151.66** |

The displacement is matched between the v4 and v5 arms: v5 `0.488`, v4 add
`0.478`. At that matched dose, v5 delivers 8.4 points more French for 4.4%
more French PPL than v4 add, and it is less damaging on the off-target
English corpus.

The full-depth arm is the failure case:

| v5 setting | French | French PPL |
|---|---:|---:|
| full 2-22, mix 0.25 | 75.0% | 18.58 |
| full 2-22, mix 0.50 | 98.3% | 47.47 |
| full 2-22, mix 1.00 | 95.0% | 793.19 |
| **12-22, mix 0.75** | **96.7%** | **19.40** |

Layer scope is the main collateral-damage control. Enforcing a target at every
layer is too aggressive on this model.

## Target correctness

The target check runs inside the hooked layer. `outputs.hidden_states` is
captured before the hook and produces a false residual.

```text
single-layer in-hook L12: target 0.6972, measured 0.6972
mix=1.0 in-hook:          target error 2.7e-06
```

At `mix=0.75`, the remaining target gap is the intended interpolation
residual.

## Reference implementation

- `plugins/vllm/weightless_steer/container.py`: canonical `load_glp_vector`
  reader, v5 validation, `GLPVector`.
- `tools/captain-vector/apply_transformers.py`: `set`/`basis` applier,
  target interpolation, gates, panics on unsupported combinations.
- `glp.py`: `load_vector` entry point; legacy `load_glp` remains v1-v4.
- `tests/test_glp_v5.py`: table-driven conformance tests, including
  fail-closed cases.

This PR does not add a vLLM runtime or plugin path. It adds the canonical
reader, the reference applier, and the conformance suite.

## Tests

```text
test_glp.py                         23 tests OK
test_glp_v5.py                      10 tests OK
test_gate.py                        11 tests OK
tools/captain-vector self-test      0 failures (gguf/torch env)
```

## Reproduction

The public demo repo contains:

- `vectors/french-v5-basis-late12-mix0p75.gguf`
- `results/french_language.json`
- `results/french_quality.json`
- `results/english_quality.json`
- `data/french_corpus.jsonl`

Serve the vector with `hix2`:

```bash
hix2 serve ~/models/LFM3-1.7B/model.hix2pack \
  --backend metal --gpus 0 --host 127.0.0.1 --port 18252 \
  --max-seq-len 4096 --max-active-seqs 1 --speculator none \
  --steer-file vectors/french-v5-basis-late12-mix0p75.gguf \
  --steer-alpha 1.0
```

The A/B harness is the private `lfm3-glp-tuner`; its outputs are the JSON
files in the public demo repo.

## Caveats

- 10 French and 10 English quality documents; 60 language prompts.
- One model, one engine.
- `basis` is qualified. `set` has reference tests but is not qualified on
  hix2.
- The English PPL is an ungated steer; v5 is not English-preserving.
- Refusal steering is excluded from this public demo because it uses reviewed
  harmful prompts.

## Attribution

- **LayerNavigator** (NeurIPS 2025, arXiv:2509.12989) was evaluated for layer
  selection. Its top-K early-layer sets underperformed on this target and were
  not adopted.
- Dose matching follows *How Far Can You Steer? A Capability Frontier for
  Activation Steering* (arXiv:2608.08300).
- French corpus: French Wikipedia summaries, CC BY-SA.
