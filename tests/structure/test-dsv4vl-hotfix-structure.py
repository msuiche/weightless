#!/usr/bin/env python3
"""Structural checks on the day-0 VL steering boot hotfix.

Sibling of test-dsv4-hotfix-structure.py, targeting
patches/hotfix-dsv4vl-steering-projective.py — the hotfix for the day-0
DeepSeek-V4 VL image tree (vLLM 0.28.1rc1.dev137+g5ab628dd1). Its injected
code is byte-identical to the Anemll-lane hotfix; only the anchors were
re-verified (the day-0 model.py keeps the same deferred-fold mHC
convention, so the one hook site stays ffn_out_pre_residual).

Always-on checks (no reference sources needed):

  1. the hotfix parses, exposes the 4-anchor PATCHES table, and its embedded
     code blocks (GGUF_SRC / INIT_BLOCK / FORWARD_BLOCK) are extractable;
  2. the embedded GGUF loader parses and keeps the spec enforcement
     (glp.mode=project, ffn_out_pre_residual, direction.0 rejection);
  3. the per-layer assignments in the injected INIT_BLOCK are INSIDE the
     per-layer loop (the dedent regression guard);
  4. fail-closed surface: anchors-missing + WEIGHTLESS_STEER_PATH set exits 1,
     and re-apply is a no-op;
  5. the injected blocks are byte-identical to the Anemll-lane hotfix's
     (drift guard for the "same injected code" contract).

With a reference model.py from the day-0 image (arg or
DSV4VL_REFERENCE_MODEL_PY), it also applies the hotfix to a SCRATCH COPY
(never the original) and AST-checks the result. Without one it exits 2
(SKIP) after the always-on checks.

    docker run --rm --entrypoint cat vllm-upstream-vision:k2-topk512 \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py \
      > /tmp/day0-model.py
    python3 tests/structure/test-dsv4vl-hotfix-structure.py /tmp/day0-model.py

No GPU, no torch -- the --check vector path needs torch and is not run here.
"""

from __future__ import annotations

import ast
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
HOTFIX = REPO / "patches/hotfix-dsv4vl-steering-projective.py"
ANEMLL_HOTFIX = REPO / "patches/hotfix-dsv4-steering-projective.py"

PER_LAYER_TARGETS = ("self._steer_dirs[layer_id]", "_GLP_HOOK_DIRS[layer_id]")
SPEC_TOKENS = ("glp.mode", "ffn_out_pre_residual", "direction.0")
# Injected steering code — tree-independent, must stay byte-identical between the
# VL and Anemll lanes regardless of the vLLM tree each targets.
SHARED_CODE_BLOCKS = ("MARK", "GGUF_SRC", "MODULE_BLOCK", "INIT_BLOCK",
                      "FORWARD_BLOCK", "ANCHOR_IMPORT", "REPLACEMENT_IMPORT")
# Anchor sites — tree-specific (the hook positions differ per vLLM tree). Only
# compared when both hotfixes declare the same TREE_VERSION.
TREE_ANCHORS = ("ANCHOR_MODULE", "REPLACEMENT_MODULE", "ANCHOR_INIT",
                "REPLACEMENT_INIT", "ANCHOR_FORWARD", "REPLACEMENT_FORWARD")
TREE_VERSION = "TREE_VERSION"


def extract_strings(tree: ast.AST) -> dict:
    """Evaluate module-level string assignments (constants, +-concat, Name
    refs) in source order. Enough to reconstruct the hotfix's blocks without
    executing the file."""
    out = {}

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            l, r = ev(node.left), ev(node.right)
            return l + r if l is not None and r is not None else None
        if isinstance(node, ast.Name):
            return out.get(node.id)
        return None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 \
                and isinstance(stmt.targets[0], ast.Name):
            v = ev(stmt.value)
            if v is not None:
                out[stmt.targets[0].id] = v
    return out


def check_indent_contained(block: str) -> dict:
    """For the dedent guard: locate the per-layer loop, assert each target
    assignment appears after it at greater indent, before dedent back out."""
    lines = block.splitlines()
    loop_i = loop_indent = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("for layer_id in range(config.num_hidden_layers)"):
            loop_i, loop_indent = i, len(ln) - len(ln.lstrip())
            break
    result = {"loop": loop_i is not None}
    for target in PER_LAYER_TARGETS:
        ok = False
        if loop_i is not None:
            for ln in lines[loop_i + 1:]:
                indent = len(ln) - len(ln.lstrip())
                if ln.strip() and indent <= loop_indent:
                    break  # left the loop body
                if target in ln and indent > loop_indent:
                    ok = True
                    break
        result[target] = ok
    return result


def main(ref_model: pathlib.Path | None) -> int:
    failures = 0

    def check(ok: bool, label: str, detail: str = ""):
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}"
              + (f" — {detail}" if detail and not ok else ""))
        failures += 0 if ok else 1

    src = HOTFIX.read_text()
    try:
        tree = ast.parse(src)
        check(True, "hotfix parses")
    except SyntaxError as exc:
        check(False, "hotfix parses", str(exc))
        return 1

    # 1. PATCHES table: exactly the 4 documented anchors
    n_patches = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PATCHES" for t in node.targets
        ) and isinstance(node.value, ast.Tuple):
            n_patches = len(node.value.elts)
    check(n_patches == 4, "PATCHES has the 4 anchors", f"found {n_patches}")

    blocks = extract_strings(tree)
    for name in ("MARK", "GGUF_SRC", "MODULE_BLOCK", "INIT_BLOCK", "FORWARD_BLOCK"):
        check(name in blocks, f"embedded block {name} extractable")

    # 2. the GGUF loader keeps the spec enforcement
    gguf = blocks.get("GGUF_SRC", "")
    try:
        ast.parse(gguf)
        check(True, "embedded GGUF loader parses")
    except SyntaxError as exc:
        check(False, "embedded GGUF loader parses", str(exc))
    check("_load_gguf_control_vector" in gguf, "loader entry point present")
    for tok in SPEC_TOKENS:
        check(tok in gguf, f"spec enforcement token {tok!r} in the loader")

    # 3. the dedent regression guard on the injected __init__ fragment
    guards = check_indent_contained(blocks.get("INIT_BLOCK", ""))
    check(guards.pop("loop"), "per-layer loop found in INIT_BLOCK")
    for target, ok in guards.items():
        check(ok, f"{target} inside the per-layer loop")

    # 4. fail-closed / idempotency surface
    check("failing closed" in src and "steer_requested" in src,
          "anchors-missing + WEIGHTLESS_STEER_PATH fails closed")
    check("already applied" in src, "re-apply is a no-op marker")

    # 5. drift guard: injected steering code byte-identical to the Anemll-lane
    #    hotfix (always); tree-specific anchor sites identical only when both
    #    hotfixes declare the same TREE_VERSION.
    try:
        anemll_blocks = extract_strings(ast.parse(ANEMLL_HOTFIX.read_text()))
        for name in SHARED_CODE_BLOCKS + TREE_ANCHORS:
            same_tree = blocks.get(TREE_VERSION) == anemll_blocks.get(TREE_VERSION)
            if name in TREE_ANCHORS and not same_tree:
                print(f"  [SKIP] {name} differs across trees — anchor identity "
                      "checked only on a shared vLLM tree")
                continue
            check(blocks.get(name) == anemll_blocks.get(name),
                  f"{name} identical to the Anemll-lane hotfix")
    except (OSError, SyntaxError) as exc:
        check(False, "Anemll-lane hotfix readable for the drift guard", str(exc))

    # 6. optional: apply to a scratch copy of the real day-0 model.py
    if ref_model is None:
        print("  [SKIP] no reference model.py — scratch-apply checks skipped")
        print("         (docker cat the image's model.py, pass its path)")
    elif not ref_model.is_file():
        print(f"  [SKIP] reference file not found: {ref_model}")
    else:
        with tempfile.TemporaryDirectory() as td:
            scratch = pathlib.Path(td) / "model.py"
            shutil.copy(ref_model, scratch)
            env = dict(os.environ, WEIGHTLESS_STEERING_MODEL_PY=str(scratch))
            env.pop("WEIGHTLESS_STEER_PATH", None)
            r = subprocess.run([sys.executable, str(HOTFIX)], env=env,
                               capture_output=True, text=True)
            check(r.returncode == 0 and "applied to" in r.stdout,
                  "hotfix applies to the reference model.py", r.stdout + r.stderr)
            if r.returncode == 0:
                patched = scratch.read_text()
                try:
                    ast.parse(patched)
                    check(True, "patched model.py parses")
                except SyntaxError as exc:
                    check(False, "patched model.py parses", str(exc))
                r2 = subprocess.run([sys.executable, str(HOTFIX)], env=env,
                                    capture_output=True, text=True)
                check(r2.returncode == 0 and "already applied" in r2.stdout,
                      "re-apply is a no-op", r2.stdout + r2.stderr)
            bogus = pathlib.Path(td) / "bogus.py"
            bogus.write_text("# not a model file\n")
            env2 = dict(env, WEIGHTLESS_STEERING_MODEL_PY=str(bogus),
                        WEIGHTLESS_STEER_PATH="/nonexistent.gguf")
            r3 = subprocess.run([sys.executable, str(HOTFIX)], env=env2,
                                capture_output=True, text=True)
            check(r3.returncode == 1,
                  "anchors missing + WEIGHTLESS_STEER_PATH set fails closed")

    print()
    print("dsv4vl hotfix structure: "
          + ("all checks passed" if not failures else f"{failures} failure(s)"))
    if failures:
        return 1
    return 0 if ref_model and ref_model.is_file() else 2  # 2 = partial (skip tier)


if __name__ == "__main__":
    ref = None
    if len(sys.argv) > 1:
        ref = pathlib.Path(sys.argv[1])
    elif os.environ.get("DSV4VL_REFERENCE_MODEL_PY"):
        ref = pathlib.Path(os.environ["DSV4VL_REFERENCE_MODEL_PY"])
    sys.exit(main(ref))
