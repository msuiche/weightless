# GLP v7 demo: French steering on LFM3

This is the measured reference demo for the v7 additive `basis` mode. It is an
experiment, not a production or safety claim.

v7 reuses the v5 `set`/`basis` target math and tensor names. The demo file is a
real v7 file and carries no `glp.gate`; the French arm needs no gate.

Reference and artifacts: `BlivionIaG/weightless` branch `spec/v7-integration`
and `lfm3-glp-tuner/public-demo`.

## Result

Model: `LiquidAI/LFM3-1.7B`
Reference reader/applier: this branch
Engine: local `hix2` Metal

Configuration:

```text
spec_version = 7
mode         = basis
layers       = 12..22
mix          = 0.75
alpha        = 1.0
gate         = none
```

| arm | French rate | French PPL | English PPL |
|---|---:|---:|---:|
| base | 0.0% | 12.25 | 50.12 |
| v4 add, alpha 0.2 | 88.3% | 18.59 (+51.7%) | 257.69 |
| **v7 basis, 12-22, mix 0.75** | **96.7%** | **19.40 (+58.3%)** | **151.66** |

The displacement is matched between the v4 and v7 arms: v7 `0.488`, v4 add
`0.478`. At that matched dose, v7 delivers 8.4 points more French for 4.4%
more French PPL than v4 add, and it is less damaging on the off-target
English corpus.

## Ablation

The language arm is 60 held-out prompts, 48 generated tokens, temperature 0.
Every language row below is a v7 file; the PPL column is the quality arm.

| v7 setting | French | English | other | French PPL |
|---|---:|---:|---:|---:|
| late 12-22, mix 0.50 | 81.7% | 13.3% | 5.0% | 15.67* |
| **late 12-22, mix 0.75** | **96.7%** | **0.0%** | **3.3%** | **19.40** |
| full 2-22, mix 1.00 | 95.0% | 0.0% | 5.0% | 793.19 |

Layer scope is the main collateral-damage control. Enforcing a target at every
layer is too aggressive on this model. The `15.67*` row is the measured v5
quality arm with the same basis and mix; the v7 language arm is
`results/v7_ablation_late12_mix0p5_language.json`.

## Target correctness

The target check runs inside the hooked layer. `outputs.hidden_states` is
captured before the hook and produces a false residual.

```text
mix=1.0 in-hook: target error 6.6e-06
```

At `mix=0.75`, the remaining target gap is the intended interpolation
residual; the v7 French quality file reports `0.1628` at layer 12.

## Reference implementation

- `plugins/vllm/weightless_steer/container.py`: canonical `load_glp_vector`
  reader, v5 and v7 validation, `GLPVector`.
- `tools/captain-vector/apply_transformers.py`: `set`/`basis` applier,
  target interpolation, gates, panics on unsupported combinations.
- `glp.py`: `load_vector` entry point; legacy `load_glp` remains v1-v4.
- `tests/test_glp_v5.py`: table-driven v5 and v7 conformance tests, including
  fail-closed cases.

This branch does not add a vLLM runtime or plugin path. It adds the canonical
reader, the reference applier, and the conformance suite.

## Tests

```text
test_glp.py                         23 tests OK
test_glp_v5.py                      17 tests OK (v5 + v7)
test_gate.py                        11 tests OK
tools/captain-vector self-test      0 failures (gguf/torch env)
```

## Reproduction

The public demo repo contains:

- `vectors/french-v7-basis-late12-mix0p75.gguf`
- `results/v7_french_language.json`
- `results/v7_french_quality.json`
- `results/v7_english_quality.json`
- `results/v7_ablation_late12_mix0p5_language.json`
- `results/v7_ablation_full_mix1p0_language.json`
- `results/v7_target_mix1_quality.json`
- `data/french_corpus.jsonl`

`lfm3-glp-tuner/scripts/build_v7_demo.py` rebuilds the v7 vector from the
measured v5 basis, removing the v5 gate and changing `glp.spec_version` to 7.

Serve the vector with `hix2`:

```bash
hix2 serve ~/models/LFM3-1.7B/model.hix2pack \
  --backend metal --gpus 0 --host 127.0.0.1 --port 18252 \
  --max-seq-len 4096 --max-active-seqs 1 --speculator none \
  --steer-file vectors/french-v7-basis-late12-mix0p75.gguf \
  --steer-alpha 1.0
```

## Caveats

- 10 French and 10 English quality documents; 60 language prompts.
- One model, one engine.
- `basis` is qualified. `set` has reference tests but is not qualified on
  hix2.
- The English PPL is an ungated steer; v7 is not English-preserving.
- Refusal steering is excluded from this public demo because it uses reviewed
  harmful prompts.
- v7 `basis` carries no `glp.gate`; v6 `gate.<L>` / `mod.<L>` and
  `preserve_norm` are rejected by this reference until they are ported.

## Attribution

- **LayerNavigator** (NeurIPS 2025, arXiv:2509.12989) was evaluated for layer
  selection. Its top-K early-layer sets underperformed on this target and were
  not adopted.
- Dose matching follows *How Far Can You Steer? A Capability Frontier for
  Activation Steering* (arXiv:2608.08300).
- French corpus: French Wikipedia summaries, CC BY-SA.
