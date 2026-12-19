# weightless-glp

Python distribution `weightless-glp` (import `weightless_glp`, Python 3.10+)
for the checked GLP v1–v3 reader. The package is a PyO3 extension over
[`sdk/rust/weightless-glp`](../../rust/weightless-glp/): parsing, validation,
effective-alpha lookup and fold-site mapping run in the Rust crate.

## Install

```sh
pip install ./sdk/python/weightless-glp
```

Build a wheel directly with maturin:

```sh
cd sdk/python/weightless-glp
maturin build --release
```

NumPy is the only runtime dependency.

## API

```python
from weightless_glp import StartFold, fold_site_for_direction, read_glp

glp = read_glp("vector.gguf")  # path, or bytes-like GLP data
glp.validate_for_model(model_width=4096, total_layers=40)
alpha = glp.alpha_for(38)  # alpha_default * dir_scales[0] * layer_scales[38]
site = fold_site_for_direction(38, 40)  # StartFold(layer=39)
```

`read_glp(source)` accepts a path, `bytes`, `bytearray` or `memoryview` and
returns a `GlpFile`:

- Metadata: `spec_version`, `hook_point`, `alpha_default`, `rank`,
  `orthonormal`, `dir_scales`, `layer_scales`, `width`, `meta`
- `directions`: `dict[int, np.ndarray]`; each value is a C-contiguous
  `np.float32` array of shape `(rank, width)` whose rows are the validated unit
  directions for that layer
- `alpha_for(layer, direction=0)`: `alpha_default * dir_scales[direction] *
  layer_scales[layer]`, defaulting missing scales to 1.0; returns `None` when
  the layer or direction index is absent
- `validate_for_model(model_width, total_layers)`: raises
  `GlpValidationError` on direction-width or layer-depth mismatch
- `project(hidden, layer, *, scale=1.0)`: rank-k effective-alpha projection
  on any floating array with shape `(..., width)`; preserves dtype and input
- `project_fold(stream, direction_idx, *, scale=1.0)`: v3
  `hc_fold_pre_engram` projection on a floating `[M, C, width]` stream —
  projects the mean over the `C` copies and broadcasts the same rank-k delta
  to every copy; preserves dtype and input

Both projection methods require floating input and keep `scale=0` a
bit-identical no-op, including signed zeros and NaN payloads. `project_fold`
requires a `glp.spec_version = 3` file with `hook_point = "hc_fold_pre_engram"`.

`fold_site_for_direction(direction_idx, total_layers)` returns
`StartFold(layer)` for layers below the final layer or `PostLoop()` for the
final layer. Both subclass `FoldSite` and expose `kind` (`"start_fold"` /
`"post_loop"`) and `layer` (`None` for `PostLoop`).

Errors raise `GlpValidationError`, subclassing both `GlpError` and
`ValueError`. Malformed input and unsupported GLP v4 files fail closed; `v4`
metadata keys and probe tensors are rejected. Metadata arrays are exposed as
`MetaArray(elem_type, length)`, matching the Rust reader's structurally
validated and skipped arrays.

## Qwen residual hook

A `residual_stream_post_layer` file steers the accumulated residual after
each decoder layer. `direction.N` applies at layer `N` with no offset.
`hidden` may have any leading dimensions (`[T, H]`, `[B, T, H]`, ...).

```python
import numpy as np
from weightless_glp import read_glp

glp = read_glp("qwen3.8-27b-GLP-49-L10-58-a1.0.gguf")
glp.validate_for_model(model_width, total_layers)
alpha_override = 1.0  # multiply the file's effective alpha; 0.0 is a bit-exact no-op


def steer_residual(hidden: np.ndarray, layer: int) -> np.ndarray:
    if layer not in glp.directions:
        return hidden
    # Call after the decoder layer's residual add, with hidden shape [..., H].
    return glp.project(hidden, layer, scale=alpha_override)


# Install on each decoder layer's output residual for layers in glp.directions.
```

## DeepSeek v3 fold and companion writer

A `glp.spec_version = 3`, `hc_fold_pre_engram` file steers the hyper-connection
fold. The stream is `[M, C, H]`; `project_fold` projects the mean over the `C`
copies and subtracts the same delta from every copy, leaving inter-copy
differences untouched. `direction.N` steers the fold consuming layer `N`'s
FFN write (`StartFold(N+1)` below the final layer, `PostLoop` for the final
layer). The companion attention writer is part of the site: the attention
write (`o_proj` / `wo_b`, shape `[M, H]`) is projected with the same stack and
alpha; the decoder layer at 0-based position `k` uses direction `k + 1`
(`direction.N` projects the writer of layer `N - 1`).

```python
import numpy as np
from weightless_glp import PostLoop, StartFold, fold_site_for_direction, read_glp

glp = read_glp("deepseek-v41-flash-1017-GLP-27-L11-37-a3.5.gguf")
glp.validate_for_model(model_width, total_layers)
alpha_override = 1.0  # 0.0 is a bit-exact no-op for fold and writer


def steer_fold(stream: np.ndarray, direction_idx: int) -> np.ndarray:
    # stream: [M, C, H] hyper-connection copies at the fold.
    return glp.project_fold(stream, direction_idx, scale=alpha_override)


def steer_companion_writer(attn_out: np.ndarray, layer: int) -> np.ndarray:
    # attn_out: [M, H] attention write before it enters the fold.
    direction_idx = layer + 1  # 0-based layer k uses direction k + 1
    if direction_idx not in glp.directions:
        return attn_out
    return glp.project(attn_out, direction_idx, scale=alpha_override)


for direction_idx in glp.directions:
    site = fold_site_for_direction(direction_idx, total_layers)
    if isinstance(site, StartFold):
        # Fold runs at the start of layer `site.layer`, consuming layer N's FFN write.
        install_fold_hook(
            site.layer, lambda stream, idx=direction_idx: steer_fold(stream, idx)
        )
    elif isinstance(site, PostLoop):
        # Final fold runs after the decoder loop.
        install_post_loop_hook(
            lambda stream, idx=direction_idx: steer_fold(stream, idx)
        )
    writer_layer = direction_idx - 1
    if 0 <= writer_layer < total_layers:
        install_attn_writer_hook(
            writer_layer,
            lambda attn_out, layer=writer_layer: steer_companion_writer(attn_out, layer),
        )
```

Use `glp.hook_point` to select the compatible engine path before installing
hooks; fold-site files require both the fold hook and its companion writer.

## Tests

After installing the package into the active environment:

```sh
python -m unittest discover -s sdk/python/weightless-glp/tests
```

or run the tests with pytest.
