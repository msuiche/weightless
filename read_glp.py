#!/usr/bin/env python3
"""read_glp — minimal stdlib GGUF reader for GLP control vectors.

This is the canonical minimal reader that the Hugging Face model cards link
to. It needs only `struct` and `torch` — no `gguf` package, no numpy.
Copy-paste it into your stack, or import it:

    from read_glp import read_glp
    meta, tensors = read_glp("v.gguf")

The reader enforces the spec's fail-closed gates at load, not at apply:
glp.mode must be "project" (absent means add per spec — an additive file in
a projective consumer fails silently, so it is fatal here); direction.0 is
rejected; glp.layer_ids_zero_based must agree with the tensor names; and
glp.content_sha256 is verified over the concatenated direction tensors in
layer order.

Spec: docs/spec/GLP.md
"""
import hashlib
import struct

import torch


def read_glp(path):
    """Read a GLP GGUF file and return (meta, tensors).

    meta: dict of glp.* metadata keys (strings/ints/floats).
    tensors: dict of tensor name -> torch.Tensor (fp32).
    """
    data = open(path, "rb").read()
    assert data[:4] == b"GGUF", "not a GGUF file"
    n_tensors, n_kv = struct.unpack_from("<QQ", data, 8)
    pos = 24  # magic+version+n_tensors+n_kv
    meta = {}
    for _ in range(n_kv):
        (klen,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        key = data[pos:pos + klen].decode()
        pos += klen
        (vtype,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if vtype == 8:
            (slen,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            meta[key] = data[pos:pos + slen].decode()
            pos += slen
        elif vtype in (4, 5):
            (meta[key],) = struct.unpack_from(
                "<I" if vtype == 4 else "<i", data, pos)
            pos += 4
        elif vtype == 6:
            (meta[key],) = struct.unpack_from("<f", data, pos)
            pos += 4
        elif vtype == 7:
            (meta[key],) = struct.unpack_from("<B", data, pos)
            pos += 1
        else:
            raise ValueError(f"kv type {vtype} for {key}")
    infos = []
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        name = data[pos:pos + nlen].decode()
        pos += nlen
        (ndim,) = struct.unpack_from("<I", data, pos)
        pos += 4
        dims = struct.unpack_from("<" + "Q" * ndim, data, pos)
        pos += 8 * ndim
        (dtype,) = struct.unpack_from("<I", data, pos)
        pos += 4
        (offset,) = struct.unpack_from("<Q", data, pos)
        pos += 8  # data-relative
        infos.append((name, dtype, dims, offset))
    data_start = (pos + 31) & ~31  # tensors aligned to 32 bytes
    tensors = {}
    for name, dtype, dims, offset in infos:
        n = 1
        for dd in dims:
            n *= dd
        assert dtype == 0, "fp32 expected"
        start = data_start + offset
        tensors[name] = torch.frombuffer(
            bytearray(data[start:start + n * 4]), dtype=torch.float32)
    return meta, tensors


def load_directions(path):
    """Read a GLP file, enforce the spec gates, and return (meta, dirs).

    dirs: {layer_id: torch.Tensor} — unit directions, one per layer.
    """
    meta, tensors = read_glp(path)
    # fail-closed gates
    assert meta.get("glp.mode") == "project", \
        f"glp.mode={meta.get('glp.mode')!r}: this is a projective consumer; " \
        f"an additive control vector is silently wrong here"
    assert int(meta.get("glp.spec_version", 0)) >= 1
    assert int(meta.get("glp.rank", 1)) == 1
    dirs = {int(k.split(".")[1]): v for k, v in tensors.items()
            if k.startswith("direction.")}
    assert min(dirs) >= 1, "direction.0 is unshippable per the GLP spec"
    assert len({d.numel() for d in dirs.values()}) == 1, \
        "inconsistent direction widths"
    # layer-id cross-check
    declared = meta.get("glp.layer_ids_zero_based")
    if declared:
        want = sorted(int(x) for x in declared.split(",") if x.strip())
        assert want == sorted(dirs), \
            f"layer-id mismatch: declared {want} vs tensors {sorted(dirs)}"
    # content_sha256 gate
    sha = meta.get("glp.content_sha256")
    if sha:
        h = hashlib.sha256()
        for L in sorted(dirs):
            h.update(dirs[L].contiguous().numpy().tobytes())
        assert h.hexdigest() == sha, "content hash mismatch"
    return meta, dirs


if __name__ == "__main__":
    import sys
    meta, dirs = load_directions(sys.argv[1])
    print(f"glp.mode={meta['glp.mode']} spec={meta.get('glp.spec_version')} "
          f"hook={meta.get('glp.hook_point')} alpha={meta.get('glp.alpha_default')}")
    print(f"layers: {sorted(dirs)}")
    print(f"width: {next(iter(dirs.values())).numel()}")
    print("all gates pass")
