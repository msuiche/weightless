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

`fold_site_for_direction(direction_idx, total_layers)` returns
`StartFold(layer)` for layers below the final layer or `PostLoop()` for the
final layer. Both subclass `FoldSite` and expose `kind` (`"start_fold"` /
`"post_loop"`) and `layer` (`None` for `PostLoop`).

Errors raise `GlpValidationError`, subclassing both `GlpError` and
`ValueError`. Malformed input and unsupported GLP v4 files fail closed; `v4`
metadata keys and probe tensors are rejected. Metadata arrays are exposed as
`MetaArray(elem_type, length)`, matching the Rust reader's structurally
validated and skipped arrays.

## Minimal engine integration

A NumPy serving engine can install one projective hook on the fold site
returned for each steered layer. No Torch dependency is required.

```python
import numpy as np
from weightless_glp import PostLoop, StartFold, fold_site_for_direction, read_glp

glp = read_glp("vector.gguf")
glp.validate_for_model(model_width, total_layers)


def project(hidden: np.ndarray, layer: int) -> np.ndarray:
    """Apply one layer's validated projective directions to hidden states."""
    basis = glp.directions[layer]  # (rank, width), float32
    out = hidden
    for j, direction in enumerate(basis):
        alpha = glp.alpha_for(layer, j)
        if alpha is not None and alpha != 0.0:
            out = out - alpha * (out @ direction)[..., np.newaxis] * direction
    return out


for layer in glp.directions:
    site = fold_site_for_direction(layer, total_layers)
    if isinstance(site, StartFold):
        # Runs at the start-fold of `site.layer`, consuming layer N's FFN write.
        register_hook(("start_fold", site.layer), lambda hidden, layer=layer: project(hidden, layer))
    elif isinstance(site, PostLoop):
        # Runs after the decoder loop, consuming the final layer's FFN write.
        register_hook(("post_loop", None), lambda hidden, layer=layer: project(hidden, layer))
```

Use `glp.hook_point` (`"residual_stream_post_layer"` or
`"hc_fold_pre_engram"`) to select the engine's compatible hook path before
registering the fold hooks.

## Tests

After installing the package into the active environment:

```sh
python -m unittest discover -s sdk/python/weightless-glp/tests
```

or run the tests with pytest.
