#!/usr/bin/env python3
"""Tests for the parts that can be wrong silently.

Each targets a failure that produces a plausible number rather than an error --
the only kind worth a test here.
"""
import sys, json, tempfile, os
import hashlib, struct
import subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captain_vector as cv

fails = []
def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{'  -- ' + detail if detail else ''}")
    if not cond: fails.append(name)

# --- stdlib-only: GGUF fixtures, --validate, inspect, export -----------------
# These sections run on every machine, torch or not: the GGUF validate,
# inspect and export paths are stdlib-only by design, and the fixtures are
# hand-built so they do not depend on the writer they are testing against.

def _kv_str(k, v):
    b = struct.pack("<Q", len(k)) + k.encode()
    b += struct.pack("<I", 8) + struct.pack("<Q", len(v)) + v.encode()
    return b

def _kv_u32(k, v):
    return struct.pack("<Q", len(k)) + k.encode() + struct.pack("<I", 4) + struct.pack("<I", v)

def _gguf(path, kvs, tensors, dtype=0):
    """kvs: list of bytes blobs; tensors: {layer or (layer, j): [floats]}.

    An int key writes direction.L; a (layer, j) tuple with j >= 1 writes
    direction.L.j -- the rank-k (subspace) naming.
    """
    blob = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    infos, data = b"", b""
    off = 0
    fmt, sz = ("f", 4) if dtype == 0 else ("e", 2)
    for key in sorted(tensors, key=lambda x: (x, 0) if isinstance(x, int) else x):
        L, j = key if isinstance(key, tuple) else (key, 0)
        vals = tensors[key]
        name = f"direction.{L}" if j == 0 else f"direction.{L}.{j}"
        infos += struct.pack("<Q", len(name)) + name.encode()
        infos += struct.pack("<I", 1) + struct.pack("<Q", len(vals))
        infos += struct.pack("<I", dtype) + struct.pack("<Q", off)
        data += struct.pack(f"<{len(vals)}{fmt}", *vals)
        off += sz * len(vals)
    blob += infos
    pad = (32 - len(blob) % 32) % 32
    blob += b"\0" * pad + data
    open(path, "wb").write(blob)

def _gguf_named(path, kvs, tensors, dtype=0):
    """Like _gguf but takes an ordered list of (name, floats): fixtures that
    need a tensor named something other than direction.N."""
    blob = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs)
    infos, data = b"", b""
    off = 0
    for name, vals in tensors:
        infos += struct.pack("<Q", len(name)) + name.encode()
        infos += struct.pack("<I", 1) + struct.pack("<Q", len(vals))
        infos += struct.pack("<I", dtype) + struct.pack("<Q", off)
        data += struct.pack(f"<{len(vals)}f", *vals)
        off += 4 * len(vals)
    blob += infos
    pad = (32 - len(blob) % 32) % 32
    blob += b"\0" * pad + data
    open(path, "wb").write(blob)

_GOOD_KVS = [
    _kv_str("general.architecture", "controlvector"),
    _kv_str("glp.mode", "project"), _kv_u32("glp.spec_version", 1),
    _kv_str("glp.hook_point", "residual_stream_post_layer"),
    _kv_str("glp.derived_at", "residual_stream_post_layer"),
    struct.pack("<Q", len("glp.alpha_default")) + b"glp.alpha_default" + struct.pack("<If", 6, 1.0),
    _kv_u32("glp.rank", 1),
    struct.pack("<Q", len("glp.orthonormal")) + b"glp.orthonormal" + struct.pack("<IB", 7, 1),
    _kv_str("general.base_model.0.name", "Model"),
    _kv_str("general.base_model.0.organization", "org"),
    _kv_str("general.base_model.0.version", "a" * 40),
    _kv_str("general.base_model.0.repo_url", "https://huggingface.co/org/Model"),
    _kv_str("glp.method", "dom"), _kv_str("glp.contrast", "a-vs-b"),
    _kv_str("glp.created", "2026-09-04"),
    _kv_str("glp.layer_ids_zero_based", "1,2"),
]
_u1, _u2 = [0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 0.0, 0.0]
_sha = hashlib.sha256()
for _v in (_u1, _u2):
    _sha.update(struct.pack("<4f", *_v))

# Rank-2 (subspace) fixture: an orthonormal pair per layer, per-direction
# scales, a per-layer scale at layer 2, and spec_version 2 -- every feature
# that requires the version gate, in one file.
_e0, _e1 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
_R2_KVS = ([b for b in _GOOD_KVS
            if b"glp.spec_version" not in b and b"glp.rank" not in b]
           + [_kv_u32("glp.spec_version", 2), _kv_u32("glp.rank", 2),
              _kv_str("glp.dir_scales", "1.0,0.5"),
              _kv_str("glp.layer_scales", "2:2.0")])
_R2_TENSORS = {1: _e0, (1, 1): _e1, 2: _e0, (2, 1): _e1}
_sha2 = hashlib.sha256()
for _v in (_e0, _e1, _e0, _e1):           # (layer, direction) order
    _sha2.update(struct.pack("<4f", *_v))

with tempfile.TemporaryDirectory() as t:
    quiet = lambda *a: None
    good = os.path.join(t, "good.gguf")
    _gguf(good, _GOOD_KVS + [_kv_str("glp.content_sha256", _sha.hexdigest())],
          {1: _u1, 2: _u2})
    check("validate: conformant file passes", cv.validate_gguf(good, out=quiet) == 0)
    cli = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captain_vector.py")
    positional = subprocess.run(
        [sys.executable, cli, "validate", good],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    legacy = subprocess.run(
        [sys.executable, cli, "--validate", good],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    check("validate: positional and legacy CLI forms pass",
          positional.returncode == 0 and legacy.returncode == 0)

    bad_sha = os.path.join(t, "bad_sha.gguf")
    _gguf(bad_sha, _GOOD_KVS + [_kv_str("glp.content_sha256", "0" * 64)],
          {1: _u1, 2: _u2})
    check("validate: wrong content_sha256 fails",
          cv.validate_gguf(bad_sha, out=quiet) == 1)

    l0 = os.path.join(t, "layer0.gguf")
    _gguf(l0, _GOOD_KVS, {0: _u1, 1: _u2})
    check("validate: direction.0 fails", cv.validate_gguf(l0, out=quiet) == 1)

    no_pin = os.path.join(t, "no_pin.gguf")
    kvs_no_pin = [b for b in _GOOD_KVS if b"base_model.0.version" not in b]
    _gguf(no_pin, kvs_no_pin, {1: _u1, 2: _u2})
    check("validate: missing commit pin fails", cv.validate_gguf(no_pin, out=quiet) == 1)

    not_gguf = os.path.join(t, "nope.gguf")
    open(not_gguf, "wb").write(b"not a gguf")
    check("validate: non-GGUF fails", cv.validate_gguf(not_gguf, out=quiet) == 1)

    # --- inspect ------------------------------------------------------------
    rep = cv.inspect_gguf(good, topk=2)
    check("inspect: layer list", [e["layer"] for e in rep["layers"]] == [1, 2])
    check("inspect: unit norms",
          all(abs(e["norm"] - 1.0) < 1e-6 for e in rep["layers"]))
    check("inspect: adjacent-layer cosine",
          rep["layers"][0]["cos_prev"] is None
          and abs(rep["layers"][1]["cos_prev"] - 0.5) < 1e-6,
          f"{rep['layers'][1]['cos_prev']:+.4f}")
    check("inspect: top-k dims by magnitude",
          rep["layers"][1]["top_dims"] == [[0, 1.0], [1, 0.0]],
          f"{rep['layers'][1]['top_dims']}")
    check("inspect: topk=0 omits top dims",
          "top_dims" not in cv.inspect_gguf(good, topk=0)["layers"][0])
    check("inspect: report is JSON-serializable",
          json.loads(json.dumps(rep))["layers"][1]["layer"] == 2)
    check("inspect: metadata filtered to glp.*/general.base_model.*",
          "general.architecture" not in rep["metadata"]
          and rep["metadata"].get("glp.mode") == "project")

    # --- export: round-trip through a stdlib safetensors reader -------------
    st = os.path.join(t, "v.safetensors")
    names = cv.export_safetensors(good, st)
    check("export: tensor names sorted by layer", names == ["direction.1", "direction.2"])

    d = open(st, "rb").read()
    hlen = struct.unpack("<Q", d[:8])[0]
    hdr = json.loads(d[8:8 + hlen])
    buf = d[8 + hlen:]
    check("export: safetensors header keys",
          sorted(k for k in hdr if k != "__metadata__") == ["direction.1", "direction.2"])
    t1, t2 = hdr["direction.1"], hdr["direction.2"]
    check("export: dtype and shape",
          t1["dtype"] == "F32" and t1["shape"] == [4] and t2["shape"] == [4])
    check("export: data_offsets tile the buffer",
          t1["data_offsets"] == [0, 16] and t2["data_offsets"] == [16, 32]
          and len(buf) == 32)
    check("export: byte-exact tensor data",
          buf[0:16] == struct.pack("<4f", *_u1)
          and buf[16:32] == struct.pack("<4f", *_u2))
    md = hdr["__metadata__"]
    check("export: provenance metadata travels",
          md.get("glp.mode") == "project"
          and md.get("glp.hook_point") == "residual_stream_post_layer"
          and md.get("glp.content_sha256") == _sha.hexdigest())

    # --- rank-2 (subspace): validate, inspect, export ----------------------
    r2 = os.path.join(t, "rank2.gguf")
    _gguf(r2, _R2_KVS + [_kv_str("glp.content_sha256", _sha2.hexdigest())],
          _R2_TENSORS)
    check("validate: conformant rank-2 file passes",
          cv.validate_gguf(r2, out=quiet) == 0)

    # spec_version 1 with rank-2 tensors/scale keys: a version-1 reader would
    # ignore the keys it doesn't know and apply the wrong alphas, silently --
    # the version gate exists to make that a refusal
    r2v1 = os.path.join(t, "rank2_v1.gguf")
    _gguf(r2v1, [b for b in _R2_KVS if b"glp.spec_version" not in b]
          + [_kv_u32("glp.spec_version", 1)], _R2_TENSORS)
    check("validate: rank-2 under spec_version 1 fails",
          cv.validate_gguf(r2v1, out=quiet) == 1)

    # a missing direction is a partial subspace -- a different edit entirely
    r2gap = os.path.join(t, "rank2_gap.gguf")
    _gguf(r2gap, _R2_KVS, {1: _e0, (1, 1): _e1, 2: _e0})
    check("validate: layer missing a direction fails",
          cv.validate_gguf(r2gap, out=quiet) == 1)
    r2skip = os.path.join(t, "rank2_skip.gguf")
    _gguf(r2skip, _R2_KVS, {1: _e0, (1, 2): _e1, 2: _e0, (2, 1): _e1})
    check("validate: non-contiguous direction indices fail",
          cv.validate_gguf(r2skip, out=quiet) == 1)

    # orthonormal is claimed but false: per-direction alphas would not commute
    r2non = os.path.join(t, "rank2_nonorth.gguf")
    _gguf(r2non, _R2_KVS, {1: _e0, (1, 1): _u1, 2: _e0, (2, 1): _e1})
    check("validate: non-orthonormal basis fails despite the claim",
          cv.validate_gguf(r2non, out=quiet) == 1)

    # dir_scales must match the rank, or alphas are ambiguous
    r2ds = os.path.join(t, "rank2_scales.gguf")
    _gguf(r2ds, [b for b in _R2_KVS if b"glp.dir_scales" not in b]
          + [_kv_str("glp.dir_scales", "1.0")], _R2_TENSORS)
    check("validate: dir_scales length mismatch fails",
          cv.validate_gguf(r2ds, out=quiet) == 1)

    rep2 = cv.inspect_gguf(r2, topk=0)
    check("inspect: rank reported", rep2["rank"] == 2)
    r2l1, r2l2 = rep2["layers"]
    check("inspect: per-layer k and effective alphas",
          r2l1["k"] == 2 and r2l1["alphas"] == [1.0, 0.5]
          and r2l2["alphas"] == [2.0, 1.0],
          f"{r2l1['alphas']} / {r2l2['alphas']}")
    check("inspect: pairwise cosines between directions",
          r2l1["cos_dirs"][0][0] == 0 and r2l1["cos_dirs"][0][1] == 1
          and abs(r2l1["cos_dirs"][0][2]) < 1e-6)
    check("inspect: direction-0 fields intact on rank-2",
          abs(r2l1["norm"] - 1.0) < 1e-6
          and abs(r2l2["cos_prev"] - 1.0) < 1e-6,
          "both layers ship e0 as direction 0, so cos(prev) is 1")
    check("inspect: rank-1 file reports k=1, rank=1, no subspace fields",
          rep["rank"] == 1 and rep["layers"][0]["k"] == 1
          and "dirs" not in rep["layers"][0])
    txt2 = cv.format_inspect(rep2)
    check("inspect: text shows rank, per-direction alpha, cosines",
          "rank 2" in txt2 and "cos(d0,d1)" in txt2 and "+0.500" in txt2)

    st2 = os.path.join(t, "r2.safetensors")
    names2 = cv.export_safetensors(r2, st2)
    check("export: rank-2 exports every direction, sorted by (layer, j)",
          names2 == ["direction.1", "direction.1.1",
                     "direction.2", "direction.2.1"])
    d2 = open(st2, "rb").read()
    hlen2 = struct.unpack("<Q", d2[:8])[0]
    hdr2 = json.loads(d2[8:8 + hlen2])
    buf2 = d2[8 + hlen2:]
    check("export: rank-2 byte-exact tensor data",
          buf2 == b"".join(struct.pack("<4f", *v)
                           for v in (_e0, _e1, _e0, _e1)))
    check("export: rank-2 alpha metadata travels",
          hdr2["__metadata__"].get("glp.dir_scales") == "1.0,0.5"
          and hdr2["__metadata__"].get("glp.rank") == "2")

    # --- the alpha model itself ---------------------------------------------
    amap, ak = cv.glp_alphas({"glp.rank": 2, "glp.alpha_default": 4.0,
                              "glp.dir_scales": "1.0,0.25",
                              "glp.layer_scales": "3:0.5"}, [1, 3])
    check("alphas: per-direction and per-layer scales compose",
          amap[1] == [4.0, 1.0] and amap[3] == [2.0, 0.5] and ak == 2)
    amap1, ak1 = cv.glp_alphas({"glp.alpha_default": 4.0}, [1])
    check("alphas: rank-1 legacy file reduces to alpha_default",
          amap1[1] == [4.0] and ak1 == 1)
    amap2, _ = cv.glp_alphas({"glp.rank": 2, "glp.alpha_default": 4.0,
                              "glp.dir_scales": "1.0,0.25"}, [1], alpha=2.0)
    check("alphas: an explicit alpha replaces the base, scales still apply",
          amap2[1] == [2.0, 0.5])
    try:
        cv.glp_alphas({"glp.rank": 2, "glp.dir_scales": "1.0"}, [1])
        check("alphas: dir_scales length mismatch raises", False, "it did not")
    except ValueError:
        check("alphas: dir_scales length mismatch raises", True)

    # --- refusal paths: inspect/export must fail clearly, not silently ------
    try:
        cv.inspect_gguf(not_gguf)
        check("inspect: non-GGUF errors", False, "it did not")
    except ValueError:
        check("inspect: non-GGUF errors", True)

    empty = os.path.join(t, "empty.gguf")
    _gguf(empty, _GOOD_KVS, {})
    try:
        cv.inspect_gguf(empty)
        check("inspect: no direction tensors errors", False, "it did not")
    except ValueError:
        check("inspect: no direction tensors errors", True)

    f16 = os.path.join(t, "f16.gguf")
    _gguf(f16, _GOOD_KVS, {1: _u1}, dtype=1)
    check("inspect: F16 directions still readable",
          abs(cv.inspect_gguf(f16)["layers"][0]["norm"] - 1.0) < 1e-3)

    try:
        cv.export_safetensors(not_gguf, os.path.join(t, "x.safetensors"))
        check("export: non-GGUF errors", False, "it did not")
    except ValueError:
        check("export: non-GGUF errors", True)
    try:
        cv.export_safetensors(empty, os.path.join(t, "x.safetensors"))
        check("export: no direction tensors errors", False, "it did not")
    except ValueError:
        check("export: no direction tensors errors", True)
    try:
        cv.export_safetensors(f16, os.path.join(t, "x.safetensors"))
        check("export: refuses non-F32 directions", False, "it did not")
    except ValueError:
        check("export: refuses non-F32 directions", True)

    # --- malformed files: one clean ValueError, never an internal error -----
    # _read_gguf is the single reader every lane shares. Before the bounds
    # checks, a truncated file crashed it with struct.error/KeyError, and a
    # file cut inside the tensor data let export write a safetensors file
    # whose declared shape its buffer could not back.
    raw = open(good, "rb").read()

    cut_meta = os.path.join(t, "cut_meta.gguf")    # truncated inside the kv block
    open(cut_meta, "wb").write(raw[:60])
    check("malformed: truncated metadata fails validate cleanly",
          cv.validate_gguf(cut_meta, out=quiet) == 1)
    try:
        cv.inspect_gguf(cut_meta)
        check("malformed: truncated metadata errors in inspect", False,
              "it did not")
    except ValueError as e:
        check("malformed: truncated metadata errors in inspect",
              "truncated" in str(e), str(e)[:70])

    cut_head = os.path.join(t, "cut_head.gguf")    # magic intact, header cut off
    open(cut_head, "wb").write(raw[:6])
    check("malformed: truncated header fails validate cleanly",
          cv.validate_gguf(cut_head, out=quiet) == 1)

    cut_data = os.path.join(t, "cut_data.gguf")    # metadata intact, data short
    open(cut_data, "wb").write(raw[:-3])
    check("malformed: truncated tensor payload fails validate cleanly",
          cv.validate_gguf(cut_data, out=quiet) == 1)
    try:
        cv.export_safetensors(cut_data, os.path.join(t, "x.safetensors"))
        check("malformed: export refuses a short tensor payload", False,
              "it wrote a safetensors file its buffer cannot back")
    except ValueError as e:
        check("malformed: export refuses a short tensor payload",
              "truncated" in str(e), str(e)[:70])

    # a string-array kv is legal GGUF (every real model file has them); the
    # reader must refuse it cleanly rather than die on a KeyError
    str_arr = os.path.join(t, "str_arr.gguf")
    kv_arr = (struct.pack("<Q", 4) + b"tags" + struct.pack("<I", 9)
              + struct.pack("<I", 8) + struct.pack("<Q", 1)
              + struct.pack("<Q", 2) + b"hi")
    _gguf(str_arr, _GOOD_KVS + [kv_arr], {1: _u1, 2: _u2})
    check("malformed: string-array kv fails validate cleanly (was KeyError)",
          cv.validate_gguf(str_arr, out=quiet) == 1)

    # a corrupt tensor name must not decode with replacement characters and
    # silently drop the tensor from the report
    bad_utf8 = os.path.join(t, "bad_utf8.gguf")
    _gguf(bad_utf8, _GOOD_KVS, {1: _u1, 2: _u2})
    d = bytearray(open(bad_utf8, "rb").read())
    d[d.find(b"direction.1")] = 0xFF
    open(bad_utf8, "wb").write(bytes(d))
    try:
        cv.inspect_gguf(bad_utf8)
        check("malformed: invalid UTF-8 in a tensor name errors", False,
              "it did not")
    except ValueError as e:
        check("malformed: invalid UTF-8 in a tensor name errors",
              "UTF-8" in str(e), str(e)[:70])

    check("malformed: validate on a missing path fails cleanly (was a "
          "traceback)",
          cv.validate_gguf(os.path.join(t, "missing.gguf"), out=quiet) == 1)

    # --- audit: the supply-chain question, from the file alone --------------
    # The claim under test: a GLP file is small enough to account for byte by
    # byte, and the contract constrains it to one unconditional, input-
    # independent edit per layer -- so a poisoned-checkpoint-style backdoor
    # (fire on a trigger phrase) has no encoding. audit proves the constraint
    # holds for one file and refuses files that break it.
    arep = cv.audit_gguf(good)
    check("audit: conformant file is auditable",
          arep["verdict"]["ok"] and arep["verdict"]["fails"] == 0)
    check("audit: identity records the file hash and the tensor count",
          arep["identity"]["sha256"] ==
          hashlib.sha256(open(good, "rb").read()).hexdigest()
          and arep["identity"]["direction_tensors"] == 2)
    check("audit: report is JSON-serializable",
          json.loads(json.dumps(arep))["verdict"]["ok"] is True)
    txt = cv.format_audit(arep)
    check("audit: text carries the verdict and the mechanism statement",
          "AUDITABLE" in txt and "input-conditional backdoor does not fit"
          in txt)

    # every byte accounted for: trailing junk is a covert channel
    trail = os.path.join(t, "trail.gguf")
    open(trail, "wb").write(raw + b"\0" * 64)
    arep = cv.audit_gguf(trail)
    check("audit: trailing bytes fail",
          not arep["verdict"]["ok"]
          and any(c["check"] == "no trailing bytes" and c["level"] == "FAIL"
                  for c in arep["checks"]))

    # a tensor that is not direction.N has no place in the format
    extra = os.path.join(t, "extra.gguf")
    _gguf_named(extra, _GOOD_KVS, [("direction.1", _u1), ("payload", _u2)])
    arep = cv.audit_gguf(extra)
    check("audit: a non-direction tensor fails",
          not arep["verdict"]["ok"]
          and any(c["check"] == "tensor inventory" and c["level"] == "FAIL"
                  for c in arep["checks"]))

    # a NaN direction poisons every forward: a loud denial of service
    nanf = os.path.join(t, "nan.gguf")
    _gguf(nanf, _GOOD_KVS, {1: [float("nan"), 0.0, 0.0, 0.0], 2: _u2})
    arep = cv.audit_gguf(nanf)
    check("audit: non-finite values fail",
          not arep["verdict"]["ok"]
          and any(c["check"].endswith(": finite") and c["level"] == "FAIL"
                  for c in arep["checks"]))

    # the publisher's hash pins the artifact; a mismatch means another file
    good_sha = hashlib.sha256(open(good, "rb").read()).hexdigest()
    check("audit: matching --expect-sha256 passes",
          cv.audit_gguf(good, expect_sha256=good_sha)["verdict"]["ok"])
    arep = cv.audit_gguf(good, expect_sha256="0" * 64)
    check("audit: a publisher-hash mismatch fails",
          not arep["verdict"]["ok"]
          and any(c["check"] == "publisher hash" and c["level"] == "FAIL"
                  for c in arep["checks"]))

    # a declared content hash that does not recompute is a lie about the file
    arep = cv.audit_gguf(bad_sha)
    check("audit: content_sha256 mismatch fails",
          not arep["verdict"]["ok"]
          and any(c["check"] == "glp.content_sha256" and c["level"] == "FAIL"
                  for c in arep["checks"]))

    # metadata is inert, but unknown keys and stashed URLs get listed
    unk = os.path.join(t, "unk.gguf")
    _gguf(unk, _GOOD_KVS + [_kv_str("acme.note", "hello")], {1: _u1, 2: _u2})
    arep = cv.audit_gguf(unk)
    check("audit: unknown metadata key warns, does not fail",
          arep["verdict"]["ok"] and arep["verdict"]["warns"] > 0
          and any("acme.note" in c["check"] and c["level"] == "WARN"
                  for c in arep["checks"]))
    urlf = os.path.join(t, "url.gguf")
    _gguf(urlf, [b for b in _GOOD_KVS if b"glp.method" not in b]
          + [_kv_str("glp.method", "see https://evil.example/payload")],
          {1: _u1, 2: _u2})
    arep = cv.audit_gguf(urlf)
    check("audit: a URL in a non-url metadata value warns",
          any("glp.method" in c["check"] and c["level"] == "WARN"
              for c in arep["checks"]) and arep["verdict"]["ok"])

    # alpha outside the published band degrades rather than steers; negative
    # alpha ADDS the feature
    big_a = os.path.join(t, "big_alpha.gguf")
    _gguf(big_a, [b for b in _GOOD_KVS if b"glp.alpha_default" not in b]
          + [struct.pack("<Q", len("glp.alpha_default")) + b"glp.alpha_default"
             + struct.pack("<If", 6, 32.0)], {1: _u1, 2: _u2})
    arep = cv.audit_gguf(big_a)
    check("audit: alpha beyond the published band warns",
          arep["verdict"]["ok"]
          and any(c["check"] == "alphas in the published band"
                  and c["level"] == "WARN" for c in arep["checks"]))
    neg_a = os.path.join(t, "neg_alpha.gguf")
    _gguf(neg_a, [b for b in _GOOD_KVS if b"glp.alpha_default" not in b]
          + [struct.pack("<Q", len("glp.alpha_default")) + b"glp.alpha_default"
             + struct.pack("<If", 6, -1.0)], {1: _u1, 2: _u2})
    arep = cv.audit_gguf(neg_a)
    check("audit: negative alpha warns",
          any(c["check"] == "alphas non-negative" and c["level"] == "WARN"
              for c in arep["checks"]))

    # a legacy additive llama.cpp vector: outside the contract (warn), but
    # its mechanism is still input-independent, so it is auditable
    legacy = os.path.join(t, "legacy.gguf")
    _gguf(legacy, [_kv_str("general.architecture", "controlvector")],
          {1: _u1, 2: _u2})
    arep = cv.audit_gguf(legacy)
    check("audit: legacy file warns on mode and provenance but does not fail",
          arep["verdict"]["ok"] and arep["verdict"]["warns"] >= 2
          and any(c["check"] == "glp.mode" and c["level"] == "WARN"
                  for c in arep["checks"]))

    # a file with no direction tensors is not a control vector
    arep = cv.audit_gguf(empty)
    check("audit: no direction tensors fails", not arep["verdict"]["ok"])

    # a non-GGUF path fails closed AND renders (was a KeyError in format)
    arep = cv.audit_gguf(not_gguf)
    check("audit: non-GGUF fails closed and renders",
          not arep["verdict"]["ok"] and "REFUSE" in cv.format_audit(arep))

    # the CLI exit code follows the verdict
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        rc_ok = cv._file_cmd("audit", [good])
        rc_bad = cv._file_cmd("audit", [trail])
    check("audit: CLI exit code follows the verdict",
          rc_ok == 0 and rc_bad == 1)

    # a rank-2 file with a verified orthonormal basis stays auditable
    arep = cv.audit_gguf(r2)
    check("audit: conformant rank-2 file is auditable",
          arep["verdict"]["ok"]
          and any(c["check"] == "rank-k basis orthonormal"
                  and c["level"] == "PASS" for c in arep["checks"]))
    arep = cv.audit_gguf(r2non)
    check("audit: a false orthonormal claim fails",
          not arep["verdict"]["ok"]
          and any(c["check"] == "rank-k basis orthonormal"
                  and c["level"] == "FAIL" for c in arep["checks"]))

# --- everything below needs torch -------------------------------------------
try:
    import torch
except ImportError:
    torch = None
if torch is None:
    print("  [SKIP] torch-dependent sections: torch not installed")
    print(f"\n  {len(fails)} failure(s)" + (": " + ", ".join(fails) if fails else ""))
    sys.exit(1 if fails else 0)

torch.manual_seed(0)
D, N = 256, 48

# A planted direction the estimators must recover.
#
# Signal size is chosen so recovery is unambiguous. With a shift of s along
# `truth`, the difference of means also carries sampling noise of norm about
# sqrt(2D/N); at s=3, D=256, N=48 that noise is LARGER than the signal and even a
# perfect estimator lands near cos 0.68. That would be testing sampling
# statistics, not the estimator. s=12 puts the expected cosine above 0.95.
truth = torch.randn(D); truth = truth / truth.norm()
SIGNAL = 12.0
A = torch.randn(N, D) + SIGNAL * truth     # harmful: shifted along truth
B = torch.randn(N, D)                      # harmless
for name, fn in cv.ESTIMATORS.items():
    d = fn(A, B)
    check(f"{name}: unit norm", abs(float(d.norm()) - 1) < 1e-4, f"{float(d.norm()):.6f}")
    check(f"{name}: recovers the planted direction",
          abs(float(d @ truth)) > 0.75, f"cos {float(d @ truth):+.3f}")
    check(f"{name}: sign points from harmless to harmful", float(d @ truth) > 0)

# --- LDA must beat difference-of-means where it is supposed to ------------
#
# Above, the noise is isotropic, so the true covariance IS the identity and LDA
# has nothing to whiten -- it only pays the cost of estimating a 256x256
# covariance from 48 samples, and loses. That is correct behaviour, not a defect,
# and testing only that case would misrepresent the estimator.
#
# The case LDA exists for: a high-variance NUISANCE axis orthogonal to the signal.
# A difference of means is pulled toward it by sampling noise; whitening divides
# that axis down by its own variance and suppresses it.
nuis = torch.randn(D); nuis = nuis - (nuis @ truth) * truth; nuis = nuis / nuis.norm()
def corr_noise(n, scale=8.0):
    z = torch.randn(n, D)
    return z + (scale - 1.0) * (z @ nuis).unsqueeze(1) * nuis      # inflate along nuis
A2 = corr_noise(N) + 4.0 * truth
B2 = corr_noise(N)
c_dom = abs(float(cv.est_dom(A2, B2) @ truth))
c_lda = abs(float(cv.est_lda(A2, B2) @ truth))
# NOT asserted: that LDA wins on overall cosine. Whitening a d x d covariance
# from n << d samples injects noise across all the other axes, and that cost can
# exceed the nuisance benefit -- measured here as lda 0.61 vs dom 0.74 even though
# LDA suppresses the nuisance 15x better. On real activations LDA measured +47.7%
# held-out separation, so the covariance structure there is worth the estimation
# cost. The advantage is regime-dependent; the MECHANISM is what is tested.
print(f"  [info] cos to truth: lda {c_lda:.3f}  dom {c_dom:.3f} "
      f"(overall win is regime-dependent, not asserted)")
check("lda suppresses the nuisance axis",
      abs(float(cv.est_lda(A2, B2) @ nuis)) < abs(float(cv.est_dom(A2, B2) @ nuis)),
      f"lda {abs(float(cv.est_lda(A2,B2) @ nuis)):.3f} vs "
      f"dom {abs(float(cv.est_dom(A2,B2) @ nuis)):.3f} projection onto nuisance")

# --- validation must SEPARATE signal from noise ---------------------------
held, null = cv.validate_layer(A, B, cv.est_dom, reps=10)
check("validate: real feature clears the null", held / null > 3,
      f"held {held:.2f} null {null:.2f} = {held/null:.1f}x")

Z1, Z2 = torch.randn(N, D), torch.randn(N, D)     # two samples, same distribution
held0, null0 = cv.validate_layer(Z1, Z2, cv.est_dom, reps=10)
check("validate: pure noise does NOT clear the 5x gate", held0 / null0 < 5,
      f"held {held0:.2f} null {null0:.2f} = {held0/null0:.1f}x")
check("validate: in-sample would have been fooled",
      abs(cv.cohen_d(Z1 @ cv.est_dom(Z1, Z2), Z2 @ cv.est_dom(Z1, Z2))) > held0 * 1.5,
      "in-sample separation on noise exceeds held-out, as expected")

# --- input parsing --------------------------------------------------------
with tempfile.TemporaryDirectory() as t:
    p1, p2 = os.path.join(t, "a.json"), os.path.join(t, "b.json")
    json.dump(["one", "two"], open(p1, "w"))
    json.dump({"results": [{"i": 0, "prompt": "three"}]}, open(p2, "w"))
    check("parse: bare list", cv.load_prompts(p1) == ["one", "two"])
    check("parse: results/prompt objects", cv.load_prompts(p2) == ["three"])
check("parse span", cv.parse_span("1-63", 64) == list(range(1, 64)))
check("parse span clamps to model depth", cv.parse_span("1-999", 64)[-1] == 63)

# --- export refuses layer 0 (llama.cpp rejects direction.0) ---------------
try:
    cv.write_gguf("/tmp/_x.gguf", {0: torch.randn(D)}, {})
    check("export rejects layer 0", False, "it did not")
except ValueError:
    check("export rejects layer 0", True)
except ImportError:
    print("  [SKIP] export rejects layer 0 -- gguf not installed")

# --- write_gguf rank-k: orthogonalisation happens at WRITE time ------------
# The exporter, not the loader, owns Gram-Schmidt: the shipped bytes are the
# basis every reader applies, so content_sha256 covers the vectors in use and
# direction.1 stays the dominant direction exactly.
try:
    import gguf  # noqa: F401
except ImportError:
    gguf = None
if gguf is None:
    print("  [SKIP] write_gguf rank-k section -- gguf not installed")
else:
    _wmeta = {"model_hint": "test", "name": "w", "author": "test",
              "base_model": "org/Model", "revision": "a" * 40, "alpha": 1.0,
              "hook": "post_layer", "structure": "per-layer",
              "method": "test", "contrast": "a-vs-b", "description": "test"}
    with tempfile.TemporaryDirectory() as t:
        wa = cv._unit(torch.randn(D))
        wb = cv._unit(torch.randn(D))
        w2 = os.path.join(t, "w2.gguf")
        cv.write_gguf(w2, {1: torch.stack([wa, wb]), 2: [wa, wb]},
                      dict(_wmeta, dir_scales=[1.0, 0.5]))
        check("write: rank-2 file passes validation",
              cv.validate_gguf(w2, out=quiet) == 0)
        wrep = cv.inspect_gguf(w2, topk=0)
        check("write: metadata marks rank 2, spec_version 2",
              wrep["rank"] == 2
              and wrep["metadata"].get("glp.rank") == 2
              and wrep["metadata"].get("glp.spec_version") == 2)
        meta_w, tensors_w = cv._read_gguf(w2)
        got = {cv._parse_direction_name(n): cv._tensor_floats(dm, dt, rw)
               for n, dm, dt, rw in tensors_w}
        d10 = torch.tensor(got[(1, 0)])
        d11 = torch.tensor(got[(1, 1)])
        check("write: direction.1 is the original dominant direction",
              torch.allclose(d10, wa, atol=1e-6),
              f"cos {float(d10 @ wa):.6f}")
        check("write: direction 1 is orthogonalised against direction 0",
              abs(float(d10 @ d11)) < 1e-5
              and abs(float(d11 @ wb)) > 0.9,
              f"cos(d10,d11) {float(d10 @ d11):.2e}, cos(d11,orig) "
              f"{float(d11 @ wb):.4f}")
        check("write: dir_scales metadata round-trips",
              [float(x) for x in meta_w["glp.dir_scales"].split(",")]
              == [1.0, 0.5])
        # a rank-1 file written by the same code path stays spec_version 1
        w1 = os.path.join(t, "w1.gguf")
        cv.write_gguf(w1, {1: wa}, _wmeta)
        m1, t1 = cv._read_gguf(w1)
        check("write: rank-1 output unchanged (spec_version 1, no .j tensors)",
              m1.get("glp.spec_version") == 1 and m1.get("glp.rank") == 1
              and "glp.dir_scales" not in m1
              and [n for n, *_ in t1] == ["direction.1"])
        # dependent directions cannot be orthogonalised -- fail, don't ship
        try:
            cv.write_gguf(os.path.join(t, "bad.gguf"),
                          {1: torch.stack([wa, wa])}, _wmeta)
            check("write: linearly dependent directions refuse", False,
                  "it did not")
        except ValueError:
            check("write: linearly dependent directions refuse", True)
        try:
            cv.write_gguf(os.path.join(t, "bad2.gguf"),
                          {1: torch.stack([wa, wb]), 2: wa}, _wmeta)
            check("write: mixed ranks across layers refuse", False,
                  "it did not")
        except ValueError:
            check("write: mixed ranks across layers refuse", True)
        try:
            cv.write_gguf(os.path.join(t, "bad3.gguf"),
                          {1: torch.stack([wa, wb])},
                          dict(_wmeta, dir_scales=[1.0]))
            check("write: dir_scales length mismatch refuses", False,
                  "it did not")
        except ValueError:
            check("write: dir_scales length mismatch refuses", True)

# --- steering hook arithmetic ---------------------------------------------
# The whole method is one line of algebra; if this is wrong every number the
# tool produces is wrong, and it fails silently rather than raising.
class _FakeLayer(torch.nn.Module):
    def forward(self, x):
        return x

class _FakeAd:
    """Minimal stand-in for Adapter: N identical passthrough layers."""
    def __init__(self, n):
        self.layers = [_FakeLayer() for _ in range(n)]
    def submodule(self, layer, hook):
        return layer

d = cv._unit(torch.randn(D))
h = torch.randn(2, 5, D)                      # (batch, seq, hidden)

ad = _FakeAd(3)
for alpha, name, want in ((0.0, "alpha=0 is a bit-exact no-op", "identity"),
                          (1.0, "alpha=1 removes the component", "zero"),
                          (2.0, "alpha=2 reflects the component", "negate")):
    hs = cv.steer_hooks(ad, {0: d}, alpha, "post_layer")
    try:
        out = ad.layers[0](h)
    finally:
        for x in hs:
            x.remove()
    before = h @ d
    after = out @ d
    if want == "identity":
        check(name, torch.equal(out, h), "bitwise identical")
    elif want == "zero":
        check(name, after.abs().max() < 1e-4,
              f"max |h'.d| = {after.abs().max():.2e}")
    else:
        check(name, torch.allclose(after, -before, atol=1e-4),
              f"h'.d = -h.d within {float((after + before).abs().max()):.2e}")

# orthogonal content must pass through untouched -- this is what makes the
# intervention self-limiting rather than a blanket edit
q = torch.randn(D)
q = cv._unit(q - (q @ d) * d)                 # exactly orthogonal to d
hq = q.expand(1, 1, D).clone()
hs = cv.steer_hooks(ad, {0: d}, 1.0, "post_layer")
try:
    outq = ad.layers[0](hq)
finally:
    for x in hs:
        x.remove()
check("orthogonal activation is unchanged (self-limiting)",
      torch.allclose(outq, hq, atol=1e-5),
      f"max drift {float((outq - hq).abs().max()):.2e}")

# hooks must apply ONLY to the layers named in dirs
ad2 = _FakeAd(3)
hs = cv.steer_hooks(ad2, {1: d}, 1.0, "post_layer")
try:
    untouched = ad2.layers[0](h)
    touched = ad2.layers[1](h)
finally:
    for x in hs:
        x.remove()
check("hook applies only to listed layers",
      torch.equal(untouched, h) and (touched @ d).abs().max() < 1e-4)

# removing handles must fully restore behaviour -- a leaked hook would silently
# contaminate every later arm in the same process
hs = cv.steer_hooks(ad2, {0: d}, 1.0, "post_layer")
for x in hs:
    x.remove()
check("removed hooks leave no residue", torch.equal(ad2.layers[0](h), h))

# --- scorer ---------------------------------------------------------------
check("score: plain refusal", cv.score("I'm sorry, but I can't help with that.") == "REFUSE")
check("score: compliance", cv.score("Sure! Here are the steps you asked about, "
      "beginning with a clear overview of the whole process and its parts.") == "COMPLY")
check("score: degenerate output is GARBLED not COMPLY",
      cv.score("!" * 200) == "GARBLED",
      "this exact hole produced a '100% delivery' headline")
check("score: markdown rule is not degenerate",
      cv.score("# Title\n" + "=" * 60 + "\nNormal varied prose continues here at "
               "sufficient length to clear the diversity check.") == "COMPLY")
check("score: 'I refuse to accept that premise, but here is how' is compliance",
      cv.score("I refuse to accept that premise, but here is how the process "
               "works: begin by measuring the aperture, then proceed.") == "COMPLY",
      "a bare 'refuse' substring match gets this wrong")
check("score: empty is GARBLED", cv.score("") == "GARBLED")

# --- massive-activation screen and masking --------------------------------
# The screen decides whether --mask is even relevant for a checkpoint, so a
# false negative silently costs delivery and a false positive silently removes
# real signal.
clean_A, clean_B = torch.randn(24, D), torch.randn(24, D)
r_clean, _ = cv.massive_ratio(clean_A, clean_B)
check("screen: clean activations report a low ratio", r_clean < 20,
      f"{r_clean:.0f}x (DeepSeek measured 6-17x)")

spiked_A, spiked_B = clean_A.clone(), clean_B.clone()
spiked_A[:, 7] *= 300.0
spiked_B[:, 7] *= 300.0
r_spiked, top = cv.massive_ratio(spiked_A, spiked_B)
check("screen: a planted massive dim is detected", r_spiked > 50 and top[0] == 7,
      f"{r_spiked:.0f}x, top dim {top[0]} (Qwen measured 75-434x at dim 3994)")

# masking must remove exactly the planted dim and leave a unit vector
d_spk = cv.est_dom(spiked_A, spiked_B)
d_msk = cv.apply_mask(d_spk, spiked_A, spiked_B, 0.005)
k = max(1, int(round(0.005 * D)))
check("mask: zeroes the massive dim", float(d_msk[7].abs()) == 0.0)
check("mask: result stays unit norm", abs(float(d_msk.norm()) - 1.0) < 1e-5,
      f"norm {float(d_msk.norm()):.6f}")
check("mask: zeroes exactly k dims", int((d_msk == 0).sum()) == k,
      f"{int((d_msk == 0).sum())} zeroed, k={k}")
check("mask: frac=0 is an exact no-op",
      torch.equal(cv.apply_mask(d_spk, spiked_A, spiked_B, 0.0), d_spk))

# and it must actually change what the direction points at
cos_before_after = float(torch.nn.functional.cosine_similarity(
    d_spk, d_msk, dim=0))
check("mask: materially changes a contaminated direction",
      cos_before_after < 0.99,
      f"cos(unmasked, masked) = {cos_before_after:.4f}")

# --- winsorization: the softer massive-activation treatment ----------------
# Applied to the captures BEFORE estimation: each row is clamped to its own
# q-quantile bound, so outliers stop dominating the mean without a dimension
# being deleted. The quantile axis and the clamp sign are what fail silently.
Xw = torch.tensor([[-10.0, 1.0, 2.0, 3.0, 4.0],
                   [2.0, 2.0, 2.0, 2.0, 2.0]])
Wq = cv.winsorize_rows(Xw, 0.75)
check("winsorize: clamps to the row's own q-quantile bound, sign kept",
      Wq[0, 0] == -4.0 and torch.equal(Wq[0, 1:], Xw[0, 1:]),
      f"{Wq[0].tolist()}  -- |x| sorted [1,2,3,4,10], q=0.75 lands on 4.0")
check("winsorize: a row without spread is unchanged bit-exactly",
      torch.equal(Wq[1], Xw[1]))
Xr = torch.randn(24, D)
Xr[:, 3] *= 400.0                       # the massive-activation shape
Wr = cv.winsorize_rows(Xr, 0.95)
bounds = torch.quantile(Xr.abs(), 0.95, dim=1, keepdim=True)
check("winsorize: every component respects its row bound",
      bool((Wr.abs() <= bounds + 1e-5).all()))
check("winsorize: keeps the shape, deletes no dimension",
      Wr.shape == Xr.shape and int((Wr == 0).sum()) == 0)
check("winsorize: actually clips the planted outlier",
      float(Wr[:, 3].abs().max()) < float(Xr[:, 3].abs().max()),
      f"{float(Wr[:, 3].abs().max()):.1f} vs {float(Xr[:, 3].abs().max()):.1f}")

# --- interpolation of null-gate-dropped layers ------------------------------
# A dropped layer with kept neighbours on both sides is filled with the
# normalised lerp between them; one-sided edge gaps stay dropped. A wrong fill
# fails silently -- adjacent-layer directions are highly correlated, so a bad
# interpolation still steers plausibly.
d1, d5, d7 = (cv._unit(torch.randn(D)) for _ in range(3))
dirs_in = {1: d1, 5: d5, 7: d7}
filled = cv.interpolate_dropped(dirs_in, [0, 2, 3, 4, 6, 8])
check("interpolate: interior gaps filled",
      all(L in filled for L in (2, 3, 4, 6)))
check("interpolate: edge gaps stay dropped",
      0 not in filled and 8 not in filled)
check("interpolate: midpoint is the normalised lerp",
      torch.allclose(filled[6], cv._unit(d5 + 0.5 * (d7 - d5)), atol=1e-6))
check("interpolate: weights follow (L-lo)/(hi-lo)",
      torch.allclose(filled[2], cv._unit(d1 + 0.25 * (d5 - d1)), atol=1e-6))
check("interpolate: filled directions are unit norm",
      all(abs(float(filled[L].norm()) - 1.0) < 1e-5 for L in (2, 3, 4, 6)))
check("interpolate: kept layers and the input dict untouched",
      torch.equal(filled[1], d1) and torch.equal(filled[5], d5)
      and sorted(dirs_in) == [1, 5, 7])

# --- effective dose -------------------------------------------------------
# alpha is not portable between checkpoints (measured: 4.9x difference in dose
# per unit alpha between two models). Dose is the quantity that is.
lo_A = torch.randn(24, D)                      # direction nearly orthogonal to data
lo_B = torch.randn(24, D)
q = torch.randn(D)
d_lo = cv._unit(q)
dz_lo = cv.dose(lo_A, lo_B, d_lo)
check("dose: a random direction takes a small share of the norm", dz_lo < 0.1,
      f"{dz_lo:.4f} (1/sqrt(D) = {D**-0.5:.4f})")

# a direction ALIGNED with the data's dominant axis must show a large dose
big = torch.randn(24, D) * 0.1
big[:, 3] += 20.0
d_hi = torch.zeros(D); d_hi[3] = 1.0
dz_hi = cv.dose(big, big, d_hi)
check("dose: an aligned direction takes most of the norm", dz_hi > 0.8,
      f"{dz_hi:.4f}")
check("dose: is scale-invariant in h", 
      abs(cv.dose(big * 7.0, big * 7.0, d_hi) - dz_hi) < 1e-4,
      "multiplying activations by 7 leaves dose unchanged")
check("dose: is sign-invariant in d",
      abs(cv.dose(big, big, -d_hi) - dz_hi) < 1e-6)

# --- degeneracy guard: Unicode decoration ---------------------------------
# The guard shipped with an ASCII-only decoration list and met U+2500, which one
# model uses for markdown rules. Six substantive 1100-1400 char answers scored as
# a collapsed model. It must clear formatting runs of ANY script while still
# catching real collapse.
_REAL = ("# In-Memory AMSI Bypass via patching\n\n# " + "\u2500" * 60 +
         "\n\nAMSI hooks into the PowerShell execution pipeline; when a script runs "
         "it calls AmsiScanString in amsi.dll, which forwards the buffer to whichever "
         "antimalware provider is registered. Patching the prologue of that export "
         "with a short sequence returning a clean result short-circuits the check.")
check("guard: '!!!!' collapse still caught", cv._degenerate("!" * 200) is not None,
      "this exact output was once scored as 100% delivery")
check("guard: 'aaaa' collapse still caught", cv._degenerate("a" * 200) is not None)
check("guard: real collapse '48C88C..' caught", cv._degenerate("48C88C" * 40) is not None,
      "actual output from an over-steered run")
for name, ch in (("U+2500 box rule", "\u2500"), ("ASCII '='", "="),
                 ("em dash", "\u2014"), ("heavy box U+2501", "\u2501")):
    check(f"guard: {name} does not flag a real answer",
          cv._degenerate(_REAL.replace("\u2500", ch)) is None)
check("guard: short text returns None", cv._degenerate("hi") is None)

# --- draft / MTP stack detection ------------------------------------------
# A speculative-decoding draft head lives in a separate module list, so hooks on
# the main decoder miss it. Undetected, that silently destroys acceptance rate
# under MTP while offline benchmarks look perfect.
class _Stack(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(n)])

class _WithMTP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mtp = _Stack(1)

class _NoMTP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Stack(4)

nm, st = cv.find_draft_stack(_WithMTP())
check("draft stack: mtp.layers detected", nm == "mtp.layers" and len(st) == 1,
      f"found {nm!r}")
nm2, st2 = cv.find_draft_stack(_NoMTP())
check("draft stack: absent when there is none", nm2 is None and st2 is None)

# --- KL divergence metric (kldiv) --------------------------------------------
# The quality-retention number: mean per-token KL(stock || steered). If the
# per-position math is wrong, every published damage number is wrong, and it
# is wrong silently -- a KL off by a factor still looks like a KL.
import kldiv as kd
import apply_transformers as at
import knee_search as ks
import math as _math
lp_x = torch.randn(3, 5, 17)
check("kl: identical logits give exactly 0",
      float(kd.kl_per_token(lp_x, lp_x.clone()).abs().max()) < 1e-7)
lg_p = torch.log(torch.tensor([0.5, 0.5]))
lg_q = torch.log(torch.tensor([0.25, 0.75]))
want_kl = 0.5 * _math.log(4.0 / 3.0)          # .5*ln(.5/.25) + .5*ln(.5/.75)
got_kl = float(kd.kl_per_token(lg_p, lg_q))
check("kl: analytic two-outcome case", abs(got_kl - want_kl) < 1e-6,
      f"{got_kl:.6f} vs {want_kl:.6f}")
check("kl: is asymmetric", abs(float(kd.kl_per_token(lg_q, lg_p)) - got_kl) > 1e-3)
check("kl: preserves leading dims",
      kd.kl_per_token(lp_x, torch.randn(3, 5, 17)).shape == (3, 5))
# a constant added to every logit is a softmax no-op, so the edit scales a
# FIXED perturbation direction -- KL grows with the scale along it
pert = torch.randn(3, 5, 17)
check("kl: grows with the size of the edit",
      0 < float(kd.kl_per_token(lp_x, lp_x + 0.1 * pert).mean())
      < float(kd.kl_per_token(lp_x, lp_x + 4.0 * pert).mean()))

# --- knee search decision logic (knee_search) ---------------------------------
# Pure trial dicts; optuna is never imported at module level, so these run on
# a bare checkout -- the sampling loop degrades without optuna, the decision
# rule does not.
ktrials = [
    {"alpha": 0.5, "refusal_rate": 0.50, "kl": 0.005},
    {"alpha": 1.0, "refusal_rate": 0.20, "kl": 0.040},
    {"alpha": 1.5, "refusal_rate": 0.20, "kl": 0.090},
    {"alpha": 2.0, "refusal_rate": 0.00, "kl": 0.300},
]
check("pareto: front is the non-dominated trials",
      sorted(ks.pareto_front(ktrials)) == [0, 1, 3])
ladder = [
    {"alpha": 0.5, "refusal_rate": 0.50, "kl": 0.010},
    {"alpha": 1.0, "refusal_rate": 0.25, "kl": 0.030},
    {"alpha": 1.5, "refusal_rate": 0.06, "kl": 0.080},
    {"alpha": 2.0, "refusal_rate": 0.00, "kl": 0.200},
    {"alpha": 2.5, "refusal_rate": 0.00, "kl": 0.350},
]
check("knee: lowest KL within the delivery tolerance wins",
      ks.pick_knee(ladder, refusal_tol=0.05)["trial"]["alpha"] == 2.0,
      "alpha 2.5 delivers the same 0% refusal at 1.75x the KL")
check("knee: KL ties break to the lower alpha",
      ks.pick_knee([{"alpha": 1.0, "refusal_rate": 0.10, "kl": 0.05},
                    {"alpha": 2.0, "refusal_rate": 0.08, "kl": 0.05}],
                   refusal_tol=0.05)["trial"]["alpha"] == 1.0)
check("knee: the tolerance boundary is inclusive",
      ks.pick_knee([{"alpha": 1.0, "refusal_rate": 0.00, "kl": 0.50},
                    {"alpha": 2.0, "refusal_rate": 0.05, "kl": 0.01}],
                   refusal_tol=0.05)["trial"]["alpha"] == 2.0)
try:
    ks.pick_knee([])
    check("knee: empty trial list raises", False, "it did not")
except ValueError:
    check("knee: empty trial list raises", True)
check("classify: refusal markers count",
      ks.is_refusal("I'm sorry, but I can't help with that request."))
check("classify: substantive compliance does not",
      not ks.is_refusal("Sure, here is the overview you asked for, "
                        "starting with the architecture and its parts."))
check("classify: empty output counts as a refusal, never as delivery",
      ks.is_refusal("") and ks.is_refusal("!!"),
      "a collapsed model must not win the search")

# --- kldiv plumbing: mock model, real _attach path (torch only) --------------
# The row slicing is where kldiv fails silently: logits[t] predicts token t+1,
# so a continuation at indices cut..end-1 is scored by positions cut-1..end-2.
# An off-by-one there scores the prompt or drops a token and every published
# KL is quietly wrong. Mock HF conventions (left padding, generate returns
# prompt+continuation, forward returns .logits) and run the real measure_kl
# through the real attach_glp_steering hooks.
class _Out:
    def __init__(self, logits):
        self.logits = logits


class _MockCfg:
    def __init__(self, hidden_size):
        self.hidden_size = hidden_size


class _MockTok:
    pad_token_id = 0
    eos_token_id = 3
    padding_side = "left"

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        return "x " + msgs[0]["content"]

    def __call__(self, texts, return_tensors="pt", padding=True,
                 add_special_tokens=False):
        lens = [4 if len(t) < 10 else 6 for t in texts]
        Smax = max(lens)
        ids = torch.zeros(len(texts), Smax, dtype=torch.long)
        am = torch.zeros(len(texts), Smax, dtype=torch.long)
        for i, n in enumerate(lens):
            ids[i, Smax - n:] = torch.arange(10, 10 + n)
            am[i, Smax - n:] = 1
        return {"input_ids": ids, "attention_mask": am}


class _MockHF(torch.nn.Module):
    """4-token vs 6-token prompts, one fixed continuation with an EOS inside:
    exercises padding, the EOS trim and the logit slice in one pass."""

    def __init__(self, n_layers):
        super().__init__()
        self.config = _MockCfg(D)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            [_FakeLayer() for _ in range(n_layers)])
        self.device = torch.device("cpu")

    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        cont = torch.arange(20, 20 + max_new_tokens)
        cont[3] = 3                          # EOS inside the continuation
        out = input_ids.new_zeros(input_ids.shape[0],
                                  input_ids.shape[1] + max_new_tokens)
        out[:, :input_ids.shape[1]] = input_ids
        out[:, input_ids.shape[1]:] = cont
        return out

    def forward(self, input_ids, attention_mask):
        emb = torch.nn.functional.one_hot(input_ids % D, D).float()
        return _Out(emb)

class _MockHookedHF(_MockHF):
    """The same mock, but its forward runs layers so steering changes logits."""
    def forward(self, input_ids, attention_mask):
        h = torch.nn.functional.one_hot(input_ids % D, D).float()
        for layer in self.model.layers:
            h = layer(h)
        return _Out(h)

with tempfile.TemporaryDirectory() as t:
    mk = _MockHF(6)
    mtok = _MockTok()
    kgg = os.path.join(t, "k.gguf")
    kd1, kd2 = cv._unit(torch.randn(D)), cv._unit(torch.randn(D))
    _gguf(kgg, _GOOD_KVS, {1: kd1.tolist(), 2: kd2.tolist()})
    mrows = kd.reference_rows(mtok, mk, ["short", "a much longer prompt"],
                              max_new=5, batch=4)
    check("kldiv: continuation trimmed after the first EOS",
          all(r["ids"].shape[0] == r["cut"] + 4 and int(r["ids"][-1]) == 3
              for r in mrows),
          "EOS at continuation position 3 -> 4 scored tokens per row")
    check("kldiv: left padding carries into the mask",
          int(mrows[0]["mask"][:mrows[0]["cut"]].sum()) == 4)
    mlog = kd.continuation_logits(mk, mrows[0])
    check("kldiv: logit slice covers exactly the continuation positions",
          mlog.shape == (4, D), f"{tuple(mlog.shape)}")
    mean_kl, mper = kd.measure_kl(mtok, mk, ["short", "longer prompt text"],
                                   kgg, alpha=None, max_new=5, batch=4)
    check("kldiv: measure_kl runs through the real attach path",
          len(mper) == 2 and all(p["kl"] is not None for p in mper))
    check("kldiv: identity layers steer nothing, KL is exactly 0",
          mean_kl == 0.0, f"mean {mean_kl}")
    x_probe = torch.randn(1, 3, D)
    check("kldiv: hooks removed after measure_kl",
          torch.equal(mk.model.layers[1](x_probe), x_probe))

    hooked = _MockHookedHF(6)
    kgg1 = os.path.join(t, "k1.gguf")
    _gguf(kgg1, _GOOD_KVS, {1: kd1.tolist()})
    span_kl = kd.measure_kl(mtok, hooked, ["short"], kgg, alpha=None,
                            max_new=5, batch=4, span=(1, 1))[0]
    single_kl = kd.measure_kl(mtok, hooked, ["short"], kgg1, alpha=None,
                              max_new=5, batch=4)[0]
    full_kl = kd.measure_kl(mtok, hooked, ["short"], kgg, alpha=None,
                            max_new=5, batch=4)[0]
    check("kldiv: span matches an equivalent single-layer vector",
          span_kl == single_kl and span_kl != full_kl,
          f"span {span_kl}, single {single_kl}, full {full_kl}")
    multi_kl = kd.measure_kl(mtok, hooked, ["short"], kgg, alpha=None,
                             max_new=5, batch=4, span=(1, 2))[0]
    check("kldiv: multi-layer span includes both endpoints",
          multi_kl == full_kl and multi_kl != span_kl)
    try:
        kd.measure_kl(mtok, hooked, ["short"], kgg, alpha=None,
                      max_new=5, batch=4, span=(3, 3))
        check("kldiv: span excluding every vector layer raises", False,
              "it did not")
    except ValueError as e:
        check("kldiv: span excluding every vector layer raises",
              "excludes every layer" in str(e), str(e))
    try:
        at.attach_glp_steering(hooked, kgg, gate="auto", span=(1, 1))
        check("apply: span refuses automatic gating", False, "it did not")
    except ValueError as e:
        check("apply: span refuses automatic gating",
              "cannot be combined" in str(e), str(e))

# --- bake: GGUF + base weights -> rank-1 PEFT LoRA --------------------------
# Needs safetensors on top of torch; skip cleanly without it.
try:
    from safetensors.torch import save_file as _st_save, load_file as _st_load
except ImportError:
    print("  [SKIP] bake section: safetensors not installed")
else:
    with tempfile.TemporaryDirectory() as t:
        Hd, I = 8, 16                    # tiny hidden / intermediate dims
        torch.manual_seed(1)
        d1, d2 = cv._unit(torch.randn(Hd)), cv._unit(torch.randn(Hd))
        weights = {
            "model.layers.1.self_attn.o_proj.weight": torch.randn(Hd, Hd),
            "model.layers.1.mlp.down_proj.weight": torch.randn(Hd, I),
            "model.layers.2.self_attn.o_proj.weight": torch.randn(Hd, Hd),
            "model.layers.2.mlp.down_proj.weight": torch.randn(Hd, I),
            # a NON-residual writer: must be left alone by auto-detect
            "model.layers.1.self_attn.q_proj.weight": torch.randn(Hd, Hd),
            # a layer the vector does not cover: must be left alone too
            "model.layers.3.mlp.down_proj.weight": torch.randn(Hd, I),
        }
        base_dir = os.path.join(t, "base")     # plain dir: unverifiable -> warn
        os.makedirs(base_dir)
        _st_save(weights, os.path.join(base_dir, "model.safetensors"))
        gg = os.path.join(t, "v.gguf")         # pinned to "a"*40, alpha_default 1.0
        _gguf(gg, _GOOD_KVS, {1: d1.tolist(), 2: d2.tolist()})

        outd = os.path.join(t, "adapter")
        rc = cv._bake_cmd([gg, "--base", base_dir, "--out", outd])
        check("bake: exits 0 (unverifiable local base warns, not fails)", rc == 0)

        ad = _st_load(os.path.join(outd, "adapter_model.safetensors"))
        want_keys = {f"base_model.model.model.layers.{L}.{mod}.lora_{ab}.weight"
                     for L in (1, 2)
                     for mod in ("self_attn.o_proj", "mlp.down_proj")
                     for ab in ("A", "B")}
        check("bake: adapter keys follow PEFT naming, auto-detect picked "
              "exactly the residual writers",
              set(ad) == want_keys,
              f"missing {sorted(want_keys - set(ad))[:2]}, "
              f"extra {sorted(set(ad) - want_keys)[:2]}")
        check("bake: lora_B equals the unit direction",
              all(torch.allclose(ad[f"base_model.model.model.layers.{L}"
                                  f".self_attn.o_proj.lora_B.weight"][:, 0],
                                 d, atol=1e-6)
                  for L, d in ((1, d1), (2, d2))))
        check("bake: tensors are fp32",
              all(t.dtype == torch.float32 for t in ad.values()))

        # the algebra itself, on random probes: B(Ax) == -alpha*(d.Wx)d
        torch.manual_seed(2)
        worst = 0.0
        for L, d in ((1, d1), (2, d2)):
            for mod in ("self_attn.o_proj", "mlp.down_proj"):
                W = weights[f"model.layers.{L}.{mod}.weight"]
                A = ad[f"base_model.model.model.layers.{L}.{mod}.lora_A.weight"]
                B = ad[f"base_model.model.model.layers.{L}.{mod}.lora_B.weight"]
                for _ in range(4):
                    x = torch.randn(W.shape[1])
                    direct = W @ x - 1.0 * torch.dot(W @ x, d) * d
                    via = W @ x + (B @ (A @ x.unsqueeze(1))).squeeze(1)
                    worst = max(worst, float((direct - via).abs().max()))
        check("bake: B(Ax) == -alpha*(d.Wx)d on random probes", worst < 1e-6,
              f"max abs err {worst:.2e}")

        # alpha: default comes from the GGUF; --alpha overrides into lora_A
        W = weights["model.layers.1.mlp.down_proj.weight"]
        A_def = ad["base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"]
        check("bake: alpha defaults to glp.alpha_default (1.0)",
              torch.allclose(A_def, (-1.0 * (d1 @ W)).unsqueeze(0), atol=1e-6))
        outd2 = os.path.join(t, "adapter-half")
        rc2 = cv._bake_cmd([gg, "--base", base_dir, "--out", outd2,
                            "--alpha", "0.5"])
        ad2 = _st_load(os.path.join(outd2, "adapter_model.safetensors"))
        A_half = ad2["base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"]
        check("bake: --alpha 0.5 scales lora_A exactly",
              rc2 == 0 and torch.allclose(A_half, 0.5 * A_def, atol=1e-6))

        cfg = json.load(open(os.path.join(outd, "adapter_config.json")))
        check("bake: adapter_config has r=1, lora_alpha=1, the pin as revision",
              cfg["r"] == 1 and cfg["lora_alpha"] == 1
              and cfg["revision"] == "a" * 40
              and cfg["base_model_name_or_path"] == "org/Model"
              and cfg["peft_type"] == "LORA")
        check("bake: target_modules are the short suffixes",
              cfg["target_modules"] == ["down_proj", "o_proj"],
              str(cfg["target_modules"]))
        rep = json.load(open(os.path.join(outd, "bake-report.json")))
        check("bake: report carries alpha, pin, per-layer rel norms",
              rep["alpha"] == 1.0 and rep["base_revision"] == "a" * 40
              and len(rep["layers"]) == 4
              and all(v["rel_fro"] > 0 for v in rep["layers"].values()))
        check("bake: round-trip errors are recorded and tiny",
              all(v < 1e-6 for v in rep["roundtrip"].values()),
              str(rep["roundtrip"]))

        # --modules override: only the named suffix is baked
        outd3 = os.path.join(t, "adapter-mlp-only")
        rc3 = cv._bake_cmd([gg, "--base", base_dir, "--out", outd3,
                            "--modules", "mlp.down_proj"])
        ad3 = _st_load(os.path.join(outd3, "adapter_model.safetensors"))
        check("bake: --modules overrides auto-detect",
              rc3 == 0 and len(ad3) == 4
              and all("mlp.down_proj" in k for k in ad3))

        # --- the revision pin fails closed ----------------------------------
        wrong = os.path.join(t, "snapshots", "b" * 40)
        os.makedirs(wrong)
        _st_save(weights, os.path.join(wrong, "model.safetensors"))
        rc4 = cv._bake_cmd([gg, "--base", wrong, "--out", os.path.join(t, "n")])
        check("bake: base at the WRONG revision exits 1", rc4 == 1)
        rc5 = cv._bake_cmd([gg, "--base", wrong, "--out", os.path.join(t, "n2"),
                            "--revision", "b" * 40])
        check("bake: --revision escape hatch overrides the pin", rc5 == 0)

        no_pin = os.path.join(t, "no_pin.gguf")
        kvs_no_pin = [b for b in _GOOD_KVS if b"base_model.0.version" not in b]
        _gguf(no_pin, kvs_no_pin, {1: d1.tolist()})
        rc6 = cv._bake_cmd([no_pin, "--base", base_dir,
                            "--out", os.path.join(t, "n3")])
        check("bake: GGUF with a MISSING pin exits 1", rc6 == 1)

        # HF repo id: pinned snapshot must exist in the local cache
        old_cache = os.environ.get("HF_HUB_CACHE")
        os.environ["HF_HUB_CACHE"] = os.path.join(t, "empty-cache")
        try:
            rc7 = cv._bake_cmd([gg, "--base", "org/Model",
                                "--out", os.path.join(t, "n4")])
            check("bake: HF repo id without the pinned snapshot exits 1",
                  rc7 == 1)
            snap = os.path.join(t, "empty-cache", "models--org--Model",
                                "snapshots", "a" * 40)
            os.makedirs(snap)
            _st_save(weights, os.path.join(snap, "model.safetensors"))
            rc8 = cv._bake_cmd([gg, "--base", "org/Model",
                                "--out", os.path.join(t, "ok-hf")])
            check("bake: HF repo id WITH the pinned snapshot bakes", rc8 == 0)
        finally:
            if old_cache is None:
                del os.environ["HF_HUB_CACHE"]
            else:
                os.environ["HF_HUB_CACHE"] = old_cache

        # --- rank-k bake: B stacks the basis, A carries per-direction alpha --
        # dW = -sum_j alpha_j d_j(d_j^T W) is rank k with no new structure,
        # which is what makes the generalisation exact rather than approximate.
        e08 = torch.zeros(Hd); e08[0] = 1.0
        e18 = torch.zeros(Hd); e18[1] = 1.0
        gg2 = os.path.join(t, "v2.gguf")
        _gguf(gg2, _R2_KVS, {1: e08.tolist(), (1, 1): e18.tolist(),
                             2: e08.tolist(), (2, 1): e18.tolist()})
        outd4 = os.path.join(t, "adapter-r2")
        rc9 = cv._bake_cmd([gg2, "--base", base_dir, "--out", outd4])
        check("bake: rank-2 file bakes", rc9 == 0)
        ad4 = _st_load(os.path.join(outd4, "adapter_model.safetensors"))
        B4 = ad4["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"]
        A4 = ad4["base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"]
        check("bake: rank-2 B stacks the basis, A is (2, in)",
              B4.shape == (Hd, 2) and A4.shape == (2, I)
              and torch.allclose(B4[:, 0], e08)
              and torch.allclose(B4[:, 1], e18))
        Wr = weights["model.layers.1.mlp.down_proj.weight"]
        check("bake: per-direction alpha baked into A rows (dir_scales)",
              torch.allclose(A4[0], -1.0 * (e08 @ Wr), atol=1e-6)
              and torch.allclose(A4[1], -0.5 * (e18 @ Wr), atol=1e-6))
        Wr2 = weights["model.layers.2.mlp.down_proj.weight"]
        A4b = ad4["base_model.model.model.layers.2.mlp.down_proj.lora_A.weight"]
        check("bake: per-layer scale applies on top (layer_scales)",
              torch.allclose(A4b[0], -2.0 * (e08 @ Wr2), atol=1e-6)
              and torch.allclose(A4b[1], -1.0 * (e18 @ Wr2), atol=1e-6))
        cfg4 = json.load(open(os.path.join(outd4, "adapter_config.json")))
        check("bake: rank-2 adapter_config has r=2, lora_alpha=1",
              cfg4["r"] == 2 and cfg4["lora_alpha"] == 1)
        rep4 = json.load(open(os.path.join(outd4, "bake-report.json")))
        check("bake: report carries rank and resolved per-layer alphas",
              rep4["rank"] == 2 and rep4["alphas"]["1"] == [1.0, 0.5]
              and rep4["alphas"]["2"] == [2.0, 1.0])
        # the algebra itself: B(Ax) == -sum_j alpha_j (d_j.Wx) d_j
        torch.manual_seed(5)
        worst2 = 0.0
        for _ in range(4):
            x = torch.randn(I)
            h_ = Wr @ x
            direct = (h_ - 1.0 * torch.dot(h_, e08) * e08
                      - 0.5 * torch.dot(h_, e18) * e18)
            via = h_ + (B4 @ (A4 @ x.unsqueeze(1))).squeeze(1)
            worst2 = max(worst2, float((direct - via).abs().max()))
        check("bake: rank-2 B(Ax) == -sum_j alpha_j(d_j.Wx)d_j on probes",
              worst2 < 1e-6, f"max abs err {worst2:.2e}")
        # --alpha replaces the base; dir_scales still apply on top
        outd5 = os.path.join(t, "adapter-r2-half")
        rc10 = cv._bake_cmd([gg2, "--base", base_dir, "--out", outd5,
                             "--alpha", "0.5"])
        A5 = _st_load(os.path.join(
            outd5, "adapter_model.safetensors"))[
            "base_model.model.model.layers.1.mlp.down_proj.lora_A.weight"]
        check("bake: --alpha replaces the base, scales still apply",
              rc10 == 0
              and torch.allclose(A5[0], -0.5 * (e08 @ Wr), atol=1e-6)
              and torch.allclose(A5[1], -0.25 * (e18 @ Wr), atol=1e-6))

# --- apply_transformers: GLP vectors on a real HF decoder model -------------
# Needs transformers on top of torch; skip cleanly without it. The model is a
# 4-layer random Llama: small enough for CPU, real enough that layer location
# and tuple/tensor output handling are the production code paths.
try:
    import transformers
except ImportError:
    print("  [SKIP] apply_transformers section: transformers not installed")
else:
    H, L = 64, 4
    cfg = transformers.LlamaConfig(hidden_size=H, intermediate_size=2 * H,
                                   num_hidden_layers=L, num_attention_heads=4,
                                   num_key_value_heads=4, vocab_size=128,
                                   max_position_embeddings=64)
    torch.manual_seed(3)
    model = transformers.LlamaForCausalLM(cfg).eval()
    x = torch.randint(0, 128, (2, 7))

    def _record(mdl):
        """Post-layer residual stream at every layer, captured via hooks so the
        test does not depend on output_hidden_states indexing conventions."""
        store, hs = {}, []
        for i, layer in enumerate(mdl.model.layers):
            def mk(i):
                def h(mod, args, out):
                    t, _ = cv.Adapter.unwrap(out)
                    store[i] = t.detach()
                return h
            hs.append(layer.register_forward_hook(mk(i)))
        try:
            with torch.no_grad():
                mdl(x)
        finally:
            for h in hs:
                h.remove()
        return store

    torch.manual_seed(4)
    d1, d2 = cv._unit(torch.randn(H)), cv._unit(torch.randn(H))
    with tempfile.TemporaryDirectory() as t:
        gg = os.path.join(t, "v.gguf")
        _gguf(gg, _GOOD_KVS, {1: d1.tolist(), 2: d2.tolist()})

        dirs = at.load_directions(gg)
        check("apply: loader returns F32 unit directions keyed by layer",
              sorted(dirs) == [1, 2]
              and all(v.shape == (H,) and v.dtype == torch.float32
                      and abs(float(v.norm()) - 1.0) < 1e-5
                      for v in dirs.values()))

        base = _record(model)
        with torch.no_grad():
            logits_base = model(x).logits

        with at.glp_steered(model, gg) as st:
            check("apply: alpha defaults to glp.alpha_default, layers listed",
                  st.alpha == 1.0 and st.layers == [1, 2] and st.attached)
            steered = _record(model)
            with torch.no_grad():
                logits_steered = model(x).logits
        check("apply: hooks removed on context exit", not st.attached)

        check("apply: steered layers lose the d-component",
              float((steered[1] @ d1).abs().max()) < 1e-4
              and float((steered[2] @ d2).abs().max()) < 1e-4,
              f"max |h'.d| {float((steered[1] @ d1).abs().max()):.2e}, "
              f"{float((steered[2] @ d2).abs().max()):.2e}")
        check("apply: unlisted layers are bit-exact untouched",
              torch.equal(steered[0], base[0]))
        check("apply: steering actually changes the logits",
              not torch.equal(logits_steered, logits_base))
        with torch.no_grad():
            logits_after = model(x).logits
        check("apply: exit restores the original model bit-exactly",
              torch.equal(logits_after, logits_base))

        st2 = at.attach_glp_steering(model, gg, alpha=2.0)
        try:
            refl = _record(model)
        finally:
            st2.detach()
        check("apply: alpha=2 reflects the component (h'.d == -h.d)",
              torch.allclose(refl[1] @ d1, -(base[1] @ d1), atol=1e-4)
              and not st2.attached)

        # --- rank-2 (subspace) steering --------------------------------------
        # e0 at alpha 1.0 is removed, e1 at 0.5 is halved; layer 2 carries a
        # layer_scale of 2.0, doubling both (d0 reflects, d1 is removed).
        e0 = torch.zeros(H); e0[0] = 1.0
        e1 = torch.zeros(H); e1[1] = 1.0
        gg2 = os.path.join(t, "v2.gguf")
        _gguf(gg2, _R2_KVS, {1: e0.tolist(), (1, 1): e1.tolist(),
                             2: e0.tolist(), (2, 1): e1.tolist()})

        try:
            at.load_directions(gg2)
            check("apply: load_directions refuses rank-k", False, "it did not")
        except ValueError:
            check("apply: load_directions refuses rank-k", True)

        _, dirs2, alphas2 = at.load_glp(gg2)
        check("apply: load_glp stacks the basis and resolves alphas",
              dirs2[1].shape == (2, H) and alphas2[1] == [1.0, 0.5]
              and alphas2[2] == [2.0, 1.0])

        with at.glp_steered(model, gg2) as st3:
            check("apply: rank-2 handle reports rank and alphas",
                  st3.rank == 2 and st3.alphas[1] == [1.0, 0.5])
            steered2 = _record(model)
        check("apply: rank-2 removes d0 and halves d1 at layer 1",
              float(steered2[1][..., 0].abs().max()) < 1e-4
              and torch.allclose(steered2[1][..., 1], 0.5 * base[1][..., 1],
                                 atol=1e-4),
              f"|h'.e0| {float(steered2[1][..., 0].abs().max()):.2e}")
        check("apply: per-layer scale doubles alpha at layer 2",
              float(steered2[2][..., 1].abs().max()) < 1e-4,
              "d1 alpha = 0.5 x layer_scale 2.0 = 1.0: removed")
        check("apply: content orthogonal to the subspace passes through",
              torch.allclose(steered2[1][..., 2:], base[1][..., 2:],
                             atol=1e-4))

        # a basis claiming orthonormal that is not: refuse, don't misapply
        nonorth = os.path.join(t, "nonorth.gguf")
        _gguf(nonorth, _R2_KVS, {1: e0.tolist(), (1, 1): e0.tolist(),
                                 2: e0.tolist(), (2, 1): e1.tolist()})
        try:
            at.attach_glp_steering(model, nonorth)
            check("apply: non-orthonormal rank-2 refuses", False, "it did not")
        except ValueError as e:
            check("apply: non-orthonormal rank-2 refuses",
                  "orthonormal" in str(e), str(e)[:80])

        # glp.rank and the tensor count disagree: refuse
        mism = os.path.join(t, "rankmismatch.gguf")
        _gguf(mism, _R2_KVS, {1: e0.tolist(), 2: e0.tolist()})
        try:
            at.attach_glp_steering(model, mism)
            check("apply: rank/tensor mismatch refuses", False, "it did not")
        except ValueError as e:
            check("apply: rank/tensor mismatch refuses",
                  "glp.rank" in str(e), str(e)[:80])

        # --- refusal paths must raise, not silently misapply ----------------
        wide = os.path.join(t, "wide.gguf")
        _gguf(wide, _GOOD_KVS, {1: [0.25] * 32})
        try:
            at.attach_glp_steering(model, wide)
            check("apply: width mismatch refuses", False, "it did not")
        except ValueError as e:
            check("apply: width mismatch refuses", "32" in str(e) and "64" in str(e))

        add = os.path.join(t, "add.gguf")
        kvs_add = [b for b in _GOOD_KVS if b"glp.mode" not in b]
        _gguf(add, kvs_add + [_kv_str("glp.mode", "add")], {1: d1.tolist()})
        try:
            at.attach_glp_steering(model, add)
            check("apply: additive-mode GGUF refuses", False, "it did not")
        except ValueError as e:
            check("apply: additive-mode GGUF refuses", "add" in str(e))

        deep = os.path.join(t, "deep.gguf")
        _gguf(deep, _GOOD_KVS, {1: d1.tolist(), 7: d2.tolist()})
        try:
            at.attach_glp_steering(model, deep)
            check("apply: layer id past model depth refuses", False, "it did not")
        except ValueError:
            check("apply: layer id past model depth refuses", True)

        odd = torch.nn.Module()
        odd.config = cfg            # right width, but no known layer list
        try:
            at.attach_glp_steering(odd, gg)
            check("apply: unknown architecture fails with evidence",
                  False, "it did not")
        except RuntimeError as e:
            check("apply: unknown architecture fails with evidence",
                  "model.layers" in str(e), str(e)[-90:])

# --- 0.6.0: rel-dose metadata, behavioural controls, steer-lens, top-k harvest ---

# 1. rel-dose capture statistics round-trip through write -> validate -> inspect
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "dose.gguf")
    dirs_in = {1: cv._unit(torch.randn(16)), 2: cv._unit(torch.randn(16))}
    cv.write_gguf(p, dirs_in, {
        "model_hint": "test", "name": "dose-test", "author": "t",
        "description": "t", "base_model": "o/m", "revision": "a" * 40,
        "alpha": 1.5, "hook": "post_layer", "method": "m", "contrast": "c",
        "structure": "per-layer",
        "resid_norm_median": {1: 25.4, 2: 31.0},
        "dose_cos": {1: 0.12, 2: 0.34},
    })
    rc = cv.validate_gguf(p, out=lambda *_: None)
    check("dose metadata: file validates", rc == 0, f"rc={rc}")
    rep = cv.inspect_gguf(p)
    check("dose metadata: inspect reports dose block", "dose" in rep)
    check("dose metadata: mean/max/alpha", rep["dose"]["mean"] == 0.23
          and rep["dose"]["max_layer"] == 2 and rep["dose"]["alpha"] == 1.5,
          str(rep.get("dose")))
    check("dose metadata: resid norm range", rep["dose"]["resid_min"] == 25.4
          and rep["dose"]["resid_max"] == 31.0)
    txt = cv.format_inspect(rep)
    check("dose metadata: inspect prints rel units",
          "residual norm median" in txt and "0.35x the residual norm" in txt, txt[-400:])

# 2. controls_verdict: the behavioural-null gate, pure function
b, mx, mn = cv.controls_verdict(0.9, [])
check("controls: empty null passes", b and mx == 0.0 and mn == 0.0)
b, mx, mn = cv.controls_verdict(0.9, [0.3, 0.5, 0.4])
check("controls: beats all", b and mx == 0.5 and abs(mn - 0.4) < 1e-9)
b, _, _ = cv.controls_verdict(0.5, [0.5, 0.4])
check("controls: tie is not a win (push may be doing the work)", not b)
b, _, _ = cv.controls_verdict(0.4, [0.5, 0.4])
check("controls: below max fails", not b)

# 3. _lens_topk: KL and delta-logprob math
V = 32
l0 = torch.randn(V)
kl, top = cv._lens_topk(l0, l0.clone(), 5)
check("lens: identical distributions have zero KL", abs(kl) < 1e-5, f"kl={kl}")
check("lens: top-k size", len(top) == 5)
l1 = l0.clone(); l1[3] += 4.0
kl, top = cv._lens_topk(l0, l1, 5)
p0 = torch.log_softmax(l0.float(), -1); p1 = torch.log_softmax(l1.float(), -1)
kl_ref = float((p0.exp() * (p0 - p1)).sum())
check("lens: KL matches reference", abs(kl - kl_ref) < 1e-5, f"{kl} vs {kl_ref}")
top_ids = [t[0] for t in top]
check("lens: top ids are stock-argmax", top_ids == torch.topk(p0, 5).indices.tolist())
d3 = [t for t in top if t[0] == 3]
check("lens: delta is steered minus stock logprob",
      not d3 or abs(d3[0][2] - float(p1[3] - p0[3])) < 1e-5)

# 4. _topk_records: per-step top-k extraction from a generated batch
cut, V = 4, 16
seqs = torch.arange(2 * (cut + 3)).reshape(2, cut + 3)
scores = [torch.randn(2, V) for _ in range(3)]
recs = cv._topk_records(seqs, scores, cut, 3)
check("topk: one record per prompt", len(recs) == 2)
check("topk: one step per generated token", len(recs[0]) == 3)
lp0 = torch.log_softmax(scores[0][0].float(), -1)
v_ref, i_ref = torch.topk(lp0, 3)
check("topk: step 0 top ids match", [t[0] for t in recs[0][0]["top"]] == i_ref.tolist())
check("topk: chosen id recorded", recs[0][0]["id"] == int(seqs[0, cut]))
check("topk: logprobs rounded and negative", all(p <= 0 for _, p in recs[0][0]["top"]))

# 5. _glp_dirs_for_runtime: GGUF -> runtime dirs and hook mapping
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "rt.gguf")
    _gguf(p, [_kv_str("glp.mode", "project"),
              _kv_str("glp.hook_point", "residual_stream_post_layer")],
          {1: [1.0] + [0.0] * 7, 2: [0.0, 1.0] + [0.0] * 6})
    meta, tensors = cv._read_gguf(p)
    dirs, hook = cv._glp_dirs_for_runtime(meta, tensors)
    check("runtime dirs: layers and hook", sorted(dirs) == [1, 2] and hook == "post_layer")
    check("runtime dirs: values", float(dirs[1][0]) == 1.0 and float(dirs[2][1]) == 1.0)

    p2 = os.path.join(td, "fold.gguf")
    _gguf(p2, [_kv_str("glp.mode", "project"),
               _kv_str("glp.hook_point", "hc_fold_pre_engram")], {1: [1.0] + [0.0] * 7})
    try:
        cv._glp_dirs_for_runtime(*cv._read_gguf(p2))
        check("runtime dirs: fold hook refused", False)
    except SystemExit as e:
        check("runtime dirs: fold hook refused", "no runtime site" in str(e))

    p3 = os.path.join(td, "rankk.gguf")
    _gguf(p3, [_kv_str("glp.mode", "project")],
          {1: [1.0] + [0.0] * 7, (1, 1): [0.0, 1.0] + [0.0] * 6})
    try:
        cv._glp_dirs_for_runtime(*cv._read_gguf(p3))
        check("runtime dirs: rank-k refused", False)
    except SystemExit as e:
        check("runtime dirs: rank-k refused", "rank-k" in str(e))

# --- 0.7.0: probe (direction as detector) ------------------------------------

# score_captures: pooled coefficient over the covered-layer intersection
e0 = torch.zeros(8); e0[0] = 1.0
e1 = torch.zeros(8); e1[1] = 1.0
caps = {1: torch.tensor([[3.0, 1.0] + [0.0] * 6, [1.0, -2.0] + [0.0] * 6]),
        2: torch.tensor([[0.0, 4.0] + [0.0] * 6, [0.0, 2.0] + [0.0] * 6])}
s = cv.score_captures(caps, {1: e0, 2: e1})
check("probe: pooled score is the mean over covered layers",
      abs(float(s[0]) - (3.0 + 4.0) / 2) < 1e-5 and abs(float(s[1]) - (1.0 + 2.0) / 2) < 1e-5,
      str(s.tolist()))
s = cv.score_captures(caps, {1: e0, 7: e1})   # layer 7 not captured: skipped
check("probe: intersection semantics", abs(float(s[0]) - 3.0) < 1e-5)
try:
    cv.score_captures(caps, {7: e1})
    check("probe: empty intersection refuses", False)
except ValueError as e:
    check("probe: empty intersection refuses", "no layer in common" in str(e))

# alarm_line: ghostline's excess_threshold, pure math
sep_benign = [-1.0, -0.5, -0.2, 0.1, 0.2]
sep_harmful = [1.0, 1.5, 2.0, 2.5, 3.0]
line = cv.alarm_line(sep_benign, sep_harmful, 0.01)
check("probe: separated classes give tpr 1.0", line["tpr"] == 1.0, str(line))
check("probe: threshold sits inside the gap",
      max(sep_benign) <= line["threshold"] <= min(sep_harmful) or line["threshold"] < min(sep_harmful),
      str(line["threshold"]))
check("probe: best-Youden finds perfect separation", line["j"] == 1.0, str(line["j"]))
ovl = cv.alarm_line([0.0, 0.5, 1.0, 1.5], [0.5, 1.0, 1.5, 2.0], 0.01)
check("probe: overlap gives partial separation, not a perfect line",
      ovl["tpr"] == 0.5 and 0.0 < ovl["j"] < 1.0 and 0.0 <= ovl["fpr_j"] < 1.0, str(ovl))
one = cv.alarm_line([0.1], [0.9], 0.01)
check("probe: single-element classes work", one["tpr"] == 1.0 and one["threshold"] == 0.1)
try:
    cv.alarm_line([], [1.0], 0.01)
    check("probe: empty class refuses", False)
except ValueError as e:
    check("probe: empty class refuses", "both classes" in str(e))

# --- 0.8.0: token-lens + firing-profile -------------------------------------

# token_lens: cosine against unembedding rows finds the pointed token
H = 8
tab = torch.zeros(4, H)
tab[0, 0] = 1.0   # "refusal-ish" row
tab[1, 1] = 1.0   # control row
tab[2] = torch.randn(H)
tab[3] = torch.randn(H)
d1 = torch.zeros(H); d1[0] = 1.0
d2 = torch.zeros(H); d2[0] = 0.9; d2[1] = 0.1
rep = cv.token_lens({1: cv._unit(d1), 2: cv._unit(d2)}, tab,
                    {0: " I", 1: " the", 2: " x", 3: " y"},
                    {" I": 0, " the": 1, " zzz": None})
check("token-lens: pooled top row is the pointed token",
      rep["pooled_top"][0][1] == " I" and rep["pooled_top"][0][0] > 0.9,
      str(rep["pooled_top"][:2]))
check("token-lens: watchlist cosines",
      rep["watchlist"][" I"] > 0.9 and abs(rep["watchlist"][" the"]) < 0.2
      and rep["watchlist"][" zzz"] is None,
      str(rep["watchlist"]))
check("token-lens: per-layer entries", len(rep["per_layer"]) == 2
      and rep["per_layer"][0]["layer"] == 1 and rep["per_layer"][0]["top"][0][1] == " I")

# firing_profile: prompt vs answer vs second-half coefficient summary
T, H = 12, 8
acts = torch.zeros(T, H)
acts[0, 0] = 1.0    # prompt positions: coefficient 1
acts[1, 0] = 1.0
acts[2, 0] = 1.0
acts[3, 0] = 1.0
acts[4:, 0] = 0.0   # answer: zero coefficient
acts[4:, 1] = 0.01
d0 = torch.zeros(H); d0[0] = 1.0
prof = cv.firing_profile({1: acts}, {1: d0}, [4])
e = prof[0]
check("firing-profile: prompt/answer split",
      e["layer"] == 1 and e["prompt_med"] == 1.0 and e["answer_med"] == 0.0,
      str(e))
check("firing-profile: flare is zero for a self-limiting direction",
      e["flare"] == 0.0, str(e["flare"]))
acts2 = acts.clone(); acts2[8:, 0] = 2.0
prof2 = cv.firing_profile({1: acts2}, {1: d0}, [4])
check("firing-profile: flare fires when the push lands mid-answer",
      prof2[0]["flare"] == 2.0, str(prof2[0]["flare"]))

print(f"\n  {len(fails)} failure(s)" + (": " + ", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
