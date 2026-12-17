#!/usr/bin/env python3
"""Structural and behavioral checks on the Qwen4-35B-A3B GLP-39 lane.

The stock Qwen4 lane (serve flags, engram/spec configs) is hardware-validated
only without steering; the GLP-39 integration is new. What can regress
silently without a GPU:

  1. setup.py drifts from the recipe (lane index/steering/vector repo,
     DEPLOY_MAP, CONTAINER_GREP) or the remote deploy omits the plugin files;
  2. the plugin source set is incomplete (e.g. a runtime module imported by
     weightless_runtime/__init__.py is not deployed), so the in-container pip
     install/import fails in a way only a GPU boot would show;
  3. serve-qwen4.sh stops being fail-closed: plugin install must chain into
     `exec vllm "$@"` with `&&`, the vector must be checked in host HF_CACHE
     outside dry-run, and an existing container must not be replaced;
  4. steering cannot be disabled (stock vllm entrypoint) or the stock serve
     flags drift;
  5. QWEN4_ENGRAM_CONFIG is not validated before launch;
  6. the smoke model YAML splits entries / duplicates keys (the qwen4 block
     once landed inside the qwen38 block);
  7. docs still tell users the wrong bring-up command or claim the stock 4/4
     smoke was GLP validation.

Everything except the optional PyYAML parse runs offline: bash -n, real
dry-runs with a temporary env file, and full launches against a stub docker.

Run: python3 tests/structure/test-qwen4-steering-structure.py
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
RECIPE = REPO / "lanes/qwen4"
EXAMPLE = RECIPE / ".env.qwen4.example"
SERVE = RECIPE / "serve-qwen4.sh"
LANE_README = RECIPE / "README.md"
ROOT_README = REPO / "README.md"
MODELS_YML = REPO / "tests/smoke/models.yml"

LANE_INDEX = 11
CONTAINER = "qwen4"
PORT = "8888"
IMAGE = ("vllm/vllm-openai:qwen4-arm64-cu132"
         "@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67")
MODEL_REPO = "GBNetwork/Qwen4-35B-A3B-NVFP4"
MODEL_REVISION = "5a429bd40c024531c5bd588b2160ca65b90a177c"
SERVED = "qwen4-35b-a3b"
VECTOR_REPO = "msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39"
VECTOR_REVISION = "d1a5dea6131c7b7766603cb7d9e406b2227bf9f6"
VECTOR_FILE = "qwen4-perlayer-glp.gguf"
VECTOR_PATH = "/root/.cache/huggingface/qwen4-perlayer-glp.gguf"
PLUGIN_INSTALL = (
    "cp -a /opt/weightless/plugins /tmp/weightless-plugins && "
    "python3 -m pip install --no-deps --no-build-isolation "
    "/tmp/weightless-plugins/vllm && exec vllm \"$@\""
)

REQUIRED_KEYS = [
    "QWEN4_IMAGE", "MODEL_ID", "MODEL_REVISION", "HF_CACHE", "CONTAINER_NAME", "VLLM_PORT",
    "SERVED_MODEL_NAME", "MAX_MODEL_LEN", "GPU_MEMORY_UTILIZATION",
    "MAX_NUM_SEQS", "MAX_NUM_BATCHED_TOKENS", "QWEN4_ENGRAM_CONFIG",
    "QWEN4_SPEC_CONFIG", "WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_ALPHA",
]

EXPECTED_DEPLOY = {
    "lanes/qwen4/.env.qwen4": "qwen4/lanes/qwen4/.env.qwen4",
    "lanes/qwen4/serve-qwen4.sh": "qwen4/lanes/qwen4/serve-qwen4.sh",
    "plugins/vllm/pyproject.toml": "qwen4/plugins/vllm/pyproject.toml",
    "plugins/vllm/README.md": "qwen4/plugins/vllm/README.md",
    "plugins/vllm/weightless_steer/__init__.py": "qwen4/plugins/vllm/weightless_steer/__init__.py",
    "plugins/vllm/weightless_steer/plugin.py": "qwen4/plugins/vllm/weightless_steer/plugin.py",
    "plugins/vllm/weightless_steer/container.py": "qwen4/plugins/vllm/weightless_steer/container.py",
    "plugins/vllm/weightless_steer/core.py": "qwen4/plugins/vllm/weightless_steer/core.py",
    "plugins/vllm/weightless_steer/archs/__init__.py": "qwen4/plugins/vllm/weightless_steer/archs/__init__.py",
    "plugins/vllm/weightless_steer/archs/base.py": "qwen4/plugins/vllm/weightless_steer/archs/base.py",
    "plugins/vllm/weightless_steer/archs/qwen38fn.py": "qwen4/plugins/vllm/weightless_steer/archs/qwen38fn.py",
    "plugins/runtime/weightless_runtime/__init__.py": "qwen4/plugins/runtime/weightless_runtime/__init__.py",
    "plugins/runtime/weightless_runtime/controls.py": "qwen4/plugins/runtime/weightless_runtime/controls.py",
    # weightless_runtime/__init__.py imports .telemetry; it is directly
    # required to import the runtime package, so it must ship too.
    "plugins/runtime/weightless_runtime/telemetry.py": "qwen4/plugins/runtime/weightless_runtime/telemetry.py",
}


def load_setup():
    spec = importlib.util.spec_from_file_location("wizard", REPO / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def env_vars(text: str) -> dict[str, str]:
    """Shell-ish KEY=value parse for the example/rendered env files."""
    env = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Z0-9_]+)=(.*)$", line)
        if not m:
            continue
        words = shlex.split(m.group(2), comments=True)
        env[m.group(1)] = " ".join(words)
    return env


def set_env_line(text: str, key: str, value: str) -> str:
    line = f"{key}={value}"
    if re.search(rf"(?m)^{re.escape(key)}=.*$", text):
        return re.sub(rf"(?m)^{re.escape(key)}=.*$", lambda _m: line, text)
    return text + ("\n" if text and not text.endswith("\n") else "") + line + "\n"


def drop_env_line(text: str, key: str) -> str:
    return re.sub(rf"(?m)^{re.escape(key)}=.*\n?", "", text)


def write_config(td: pathlib.Path, hf_cache: pathlib.Path, mutate=None,
                 name: str = "env.qwen4") -> pathlib.Path:
    text = EXAMPLE.read_text().replace("<user>", "tester")
    text = set_env_line(text, "HF_CACHE", str(hf_cache))
    if mutate:
        text = mutate(text)
    cfg = td / name
    cfg.write_text(text)
    return cfg


def make_docker_stub(td: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    bindir = td / "bin"
    bindir.mkdir(parents=True)
    log = td / "docker.log"
    docker = bindir / "docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        f"printf 'ARG:%s\\n' \"$@\" >> {shlex.quote(str(log))}\n"
        "if [[ \"${1:-}\" == container && \"${2:-}\" == inspect ]]; then\n"
        "  exit \"${DOCKER_INSPECT_RC:-1}\"\n"
        "fi\n"
        "exit 0\n"
    )
    docker.chmod(0o755)
    return bindir, log


def run_serve(cfg: pathlib.Path, *args: str,
              path_prefix: pathlib.Path | None = None,
              extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["QWEN4_ENV_FILE"] = str(cfg)
    if path_prefix is not None:
        env["PATH"] = str(path_prefix) + os.pathsep + env.get("PATH", "")
    env.update(extra_env or {})
    return subprocess.run(["bash", str(SERVE), *args], env=env,
                          capture_output=True, text=True)


def opt_values(words: list[str], flag: str) -> list[str]:
    return [words[i + 1] for i, w in enumerate(words[:-1]) if w == flag]


def parse_mount(value: str) -> dict[str, str]:
    parts = value.split(",")
    out = {"type": parts[0].split("=", 1)[1]} if "=" in parts[0] else {}
    flags = set()
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k] = v
        else:
            flags.add(p)
    out["_flags"] = ",".join(sorted(flags))
    return out


def entrypoint_parts(words: list[str]) -> tuple[str, str, list[str]]:
    i = words.index("--entrypoint")
    return words[i + 1], words[i + 2], words[i + 3:]


def serve_arg_map(serve_args: list[str]) -> dict[str, object]:
    """Flag -> value(s) for the serve command (after the leading `serve`)."""
    assert serve_args and serve_args[0] == "serve", serve_args[:2]
    out: dict[str, object] = {"model": serve_args[1]}
    i = 2
    while i < len(serve_args):
        tok = serve_args[i]
        if tok.startswith("--"):
            if i + 1 < len(serve_args) and not serve_args[i + 1].startswith("--"):
                out[tok] = serve_args[i + 1]
                i += 2
            else:
                out[tok] = True
                i += 1
        else:
            i += 1
    return out


def make_unique_key_loader(yaml):
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def _construct_unique_mapping(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(
                    f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_unique_mapping,
    )
    return UniqueKeyLoader


def missing_local_imports(root: pathlib.Path, rel_files: list[str]) -> list[str]:
    """Relative imports in staged files whose target module is not staged."""
    missing = []
    for rel in rel_files:
        if not rel.endswith(".py"):
            continue
        tree = ast.parse((root / rel).read_text(), filename=rel)
        pkg = pathlib.PurePosixPath(rel).parent
        for node in ast.walk(tree):
            if not (isinstance(node, ast.ImportFrom) and node.level):
                continue
            base = pkg
            for _ in range(node.level - 1):
                base = base.parent
            module = (node.module or "").replace(".", "/")
            targets = []
            if module:
                t = base / module
                targets += [t.with_suffix(".py"), t / "__init__.py"]
            else:
                for alias in node.names:
                    targets += [base / f"{alias.name}.py", base / alias.name / "__init__.py"]
            if not any((root / t).is_file() for t in targets):
                missing.append(f"{rel}:{node.lineno} imports {'.' * node.level}{node.module or ''}")
    return missing


def main() -> int:
    try:
        import yaml
    except ImportError:
        print("  [SKIP] pyyaml not installed")
        return 0
    UniqueKeyLoader = make_unique_key_loader(yaml)

    failures = 0

    def check(ok, label, detail=""):
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}"
              + (f" -- {detail}" if detail and not ok else ""))
        failures += 0 if ok else 1

    # ---- 1. recipe files + env contract ----------------------------------
    for path, label in [(EXAMPLE, "env example ships"),
                        (SERVE, "serve script ships"),
                        (LANE_README, "lane README ships")]:
        check(path.is_file(), label)
    example_text = EXAMPLE.read_text()
    check("<user>" in example_text, "env example keeps the <user> placeholder")
    env = env_vars(example_text)
    for key in REQUIRED_KEYS:
        check(bool(env.get(key)), f"env example sets {key}")
    check(env.get("QWEN4_IMAGE") == IMAGE, "env pins the official image by digest")
    check(re.fullmatch(r"vllm/vllm-openai:qwen4-arm64-cu132@sha256:[0-9a-f]{64}",
                       env.get("QWEN4_IMAGE", "")) is not None,
          "env image digest is a full sha256")
    check(env.get("MODEL_ID") == MODEL_REPO,
          "env pins the canonical GBNetwork NVFP4 model")
    check(env.get("MODEL_REVISION") == MODEL_REVISION,
          "env pins the model revision")
    check(re.fullmatch(r"[0-9a-f]{40}", env.get("MODEL_REVISION", "")) is not None,
          "env model revision is a full 40-hex commit")
    check(env.get("CONTAINER_NAME") == CONTAINER, "env container name is the lane key")
    check(env.get("VLLM_PORT") == PORT, "env port is the lane port")
    check(env.get("SERVED_MODEL_NAME") == SERVED, "env served model name")
    check(env.get("MAX_MODEL_LEN") == "262144", "env keeps 262144 context")
    check(env.get("MAX_NUM_BATCHED_TOKENS") == "8192", "env keeps max batched tokens")
    check(env.get("WEIGHTLESS_STEER_PATH") == VECTOR_PATH,
          "env defaults WEIGHTLESS_STEER_PATH to the in-container GLP-39 path")
    check(env.get("WEIGHTLESS_STEER_ALPHA") == "1.0",
          "env serving alpha is 1.0")
    check("WEIGHTLESS_STEER_LAYERS" in env and env["WEIGHTLESS_STEER_LAYERS"] == "",
          "env optional layers default is empty")
    try:
        engram = json.loads(env.get("QWEN4_ENGRAM_CONFIG", ""))
        spec = json.loads(env.get("QWEN4_SPEC_CONFIG", ""))
        check(isinstance(engram, dict), "env engram config is a JSON object")
        check(spec.get("method") == "mtp" and spec.get("num_speculative_tokens") == 2,
              "env speculative config keeps MTP-2")
    except Exception as exc:
        check(False, "env JSON configs parse", str(exc))

    # ---- 2. setup.py lane wiring -----------------------------------------
    setup = load_setup()
    check(len(setup.LANES) > LANE_INDEX, "setup.py LANES has index 11")
    lane = setup.LANES[LANE_INDEX]
    check(lane.get("example") == "lanes/qwen4/.env.qwen4.example",
          "LANES[11] is the qwen4 recipe")
    check(lane.get("steering_supported", True) is not False,
          "LANES[11] enables steering")
    check(lane.get("steer_key") == "WEIGHTLESS_STEER_PATH",
          "LANES[11] uses WEIGHTLESS_STEER_PATH")
    check(lane.get("vector_repo") == VECTOR_REPO,
          "LANES[11] points at the published GLP-39 repo")
    check(lane.get("vector_revision") == VECTOR_REVISION,
          "LANES[11] pins the GLP-39 vector revision")
    check(re.fullmatch(r"[0-9a-f]{40}", lane.get("vector_revision", "")) is not None,
          "LANES[11] vector revision is a full 40-hex commit")
    check(lane.get("structure_test") == "tests/structure/test-qwen4-steering-structure.py",
          "LANES[11] names this structure test")
    check((REPO / lane.get("structure_test", "")).is_file(),
          "LANES[11] structure test path exists")
    check(lane.get("model_repo") == MODEL_REPO, "LANES[11] keeps the stock model")
    check(lane.get("docker_image") == IMAGE, "LANES[11] keeps the stock image")
    check(lane.get("image_key") == "QWEN4_IMAGE", "LANES[11] image_key is QWEN4_IMAGE")
    check(str(lane.get("port")) == PORT, "LANES[11] port is 8888")
    check(lane.get("nodes") == 1 and lane.get("remote_dir") == CONTAINER,
          "LANES[11] is single-node with remote_dir qwen4")
    check(sorted(lane.get("recipe_files", [])) ==
          sorted([".env.qwen4", "serve-qwen4.sh"]),
          "LANES[11] recipe_files match the recipe dir")

    deploy = setup.DEPLOY_MAP.get(LANE_INDEX)
    check(deploy is not None, "DEPLOY_MAP covers lane 11")
    deploy_map = dict(deploy or [])
    for local, remote in EXPECTED_DEPLOY.items():
        check(deploy_map.get(local) == remote,
              f"DEPLOY_MAP[11] maps {local} -> {remote}",
              f"got {deploy_map.get(local)!r}")
    for local, _remote in deploy or []:
        if local == lane.get("target"):
            continue  # generated at deploy time by the wizard
        check((REPO / local).is_file(), f"DEPLOY_MAP local exists: {local}")
    check(setup.CONTAINER_GREP.get(LANE_INDEX) == CONTAINER,
          "CONTAINER_GREP[11] is qwen4")
    check(setup.current_lanes("qwen4") == [(LANE_INDEX, "qwen4")],
          "current_lanes maps qwen4 to lane 11")
    check(setup.current_lanes("qwen38\nqwen4\nqwen38fn") ==
          [(1, "qwen38"), (LANE_INDEX, "qwen4"), (2, "qwen38fn")],
          "qwen4 does not collide with qwen38/qwen38fn matching")

    # Staged plugin tree: every file pip-install needs must travel in
    # DEPLOY_MAP[11], and no staged .py may have a missing relative import
    # (this is what catches e.g. weightless_runtime/telemetry.py drift).
    with tempfile.TemporaryDirectory() as td:
        stage = pathlib.Path(td)
        plugin_remotes = []
        for local, remote in deploy or []:
            if not local.startswith("plugins/"):
                continue
            dest = stage / remote
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / local, dest)
            plugin_remotes.append(remote)
        plugin_files = [r for r in plugin_remotes if r.startswith("qwen4/plugins/")]
        check(any(r == "qwen4/plugins/vllm/pyproject.toml" for r in plugin_files),
              "plugin pyproject.toml is deployed")
        for r in plugin_files:
            check((stage / r).is_file(), f"staged plugin file exists: {r}")
        root = stage / "qwen4/plugins"
        rel_files = [str(pathlib.PurePosixPath(r).relative_to("qwen4/plugins"))
                     for r in plugin_files]
        try:
            missing = missing_local_imports(root, rel_files)
            check(not missing, "staged plugin set has no missing relative imports",
                  "; ".join(missing))
        except SyntaxError as exc:
            check(False, "staged plugin files parse", str(exc))

    # Setup-driven deploy/asset behavior for lane 11.
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        ex = tdp / lane["example"]
        ex.parent.mkdir(parents=True)
        shutil.copyfile(EXAMPLE, ex)
        old_here = setup.HERE
        setup.HERE = td
        try:
            values = {"user": "tester", "head-ip": "192.0.2.1",
                      "hf-cache": "/home/tester/.cache/huggingface"}
            rendered = setup.lane_env(LANE_INDEX, values)
            check(rendered.get("WEIGHTLESS_STEER_PATH") == VECTOR_PATH,
                  "lane_env renders the GLP-39 steering path")
            plan = setup.asset_commands(LANE_INDEX, values, "head.local")
            plan_text = "\n".join(shlex.join(argv) for _, argv in plan)
            check(VECTOR_REPO in plan_text, "asset plan downloads the GLP-39 repo")
            check(VECTOR_FILE in plan_text, "asset plan names qwen4-perlayer-glp.gguf")
            check(f"--revision {VECTOR_REVISION}" in plan_text,
                  "asset plan pins the vector download to its revision")
            check(MODEL_REPO in plan_text, "asset plan downloads the canonical model")
            check(f"--revision {MODEL_REVISION}" in plan_text,
                  "asset plan pins the model download to its revision")
            steps = setup.deploy_commands(LANE_INDEX, values, "head.local")
            deploy_text = "\n".join(shlex.join(argv) for _, argv in steps)
            check("qwen4/lanes/qwen4" in deploy_text,
                  "deploy stages the repo-shaped lane dir")
            check("serve-qwen4.sh" in steps[-1][1][-1],
                  "deploy boots serve-qwen4.sh last")
            check(steps[-1][1][-1].endswith("serve-qwen4.sh --replace"),
                  "lane 11 deploy boot passes explicit --replace",
                  steps[-1][1][-1])
            check("qwen4/plugins/vllm" in deploy_text,
                  "deploy syncs the vllm plugin tree")
            check("qwen4/plugins/runtime/weightless_runtime" in deploy_text,
                  "deploy syncs the runtime plugin tree")
            check("weightless_runtime/telemetry.py" in deploy_text,
                  "deploy syncs the runtime telemetry module")
        finally:
            setup.HERE = old_here

    # ---- 3. smoke models.yml: complete, unique, ordered ------------------
    try:
        doc = yaml.load(MODELS_YML.read_text(), Loader=UniqueKeyLoader)
        check(isinstance(doc, dict), "models.yml parses with PyYAML")
    except Exception as exc:
        check(False, "models.yml parses with unique keys", str(exc))
        doc = None
    if isinstance(doc, dict):
        models = ((doc.get("providers") or {}).get("weightless") or {}).get("models")
        check(isinstance(models, list), "models.yml has a models list")
        models = models or []
        ids = [m.get("id") for m in models if isinstance(m, dict)]
        check(ids.count(SERVED) == 1, "models.yml has one qwen4 entry", str(ids))
        check(ids.count("qwen38-nvfp4") == 1, "models.yml has one qwen38 entry", str(ids))
        q4 = next((m for m in models if isinstance(m, dict) and m.get("id") == SERVED), None)
        q38 = next((m for m in models if isinstance(m, dict) and m.get("id") == "qwen38-nvfp4"), None)
        check(q4 is not None and q38 is not None, "both qwen entries exist")
        if q4 is not None and q38 is not None:
            check(ids.index(SERVED) > ids.index("qwen38-nvfp4"),
                  "qwen4 entry follows the qwen38 entry")
            required = {"id", "name", "baseUrl", "reasoning", "input",
                        "contextWindow", "maxTokens", "compat"}
            check(required <= set(q4), "qwen4 entry is complete (not split)",
                  f"missing {sorted(required - set(q4))}")
            check(required <= set(q38), "qwen38 entry is complete (not split)",
                  f"missing {sorted(required - set(q38))}")
            check(isinstance(q4.get("compat"), dict) and
                  len(q4.get("compat", {})) == 4,
                  "qwen4 compat block is intact")
            check(q4.get("baseUrl") == f"http://localhost:{PORT}/v1",
                  "qwen4 routes the lane port :8888")
            check(q4.get("contextWindow") == 262144,
                  "qwen4 contextWindow is 262144")
            check(q4.get("maxTokens") == 16384, "qwen4 maxTokens is 16384")
            check("GLP-39" in str(q4.get("name", "")),
                  "qwen4 smoke name reflects GLP-39", str(q4.get("name")))
            check("GLP-49" in str(q38.get("name", "")) and
                  q38.get("baseUrl") == "http://localhost:8078/v1",
                  "qwen38 entry keeps its own name/port")

    # ---- 4. serve script: syntax + dry-runs ------------------------------
    r = subprocess.run(["bash", "-n", str(SERVE)], capture_output=True, text=True)
    check(r.returncode == 0, "serve script parses (bash -n)", r.stderr)
    check("docker container inspect" in SERVE.read_text() and
          "--replace" in SERVE.read_text(),
          "serve script exposes an explicit --replace path")

    steer_words = None
    steer_serve_args = None
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        cache = tdp / "hf"  # deliberately has no vector: dry-run must not need it
        cache.mkdir()
        cfg = write_config(tdp, cache)
        r = run_serve(cfg, "--dry-run")
        check(r.returncode == 0, "steering dry-run succeeds without the vector",
              r.stderr)
        if r.returncode == 0:
            steer_words = shlex.split(r.stdout)
            check(steer_words[:2] == ["docker", "run"],
                  "dry-run emits a docker run command")
            check(CONTAINER in opt_values(steer_words, "--name"),
                  "dry-run names the lane container")
            mounts = [parse_mount(m) for m in opt_values(steer_words, "--mount")]
            hf_mount = next((m for m in mounts
                             if m.get("dst") == "/root/.cache/huggingface"), None)
            check(hf_mount is not None and
                  pathlib.Path(hf_mount.get("src", "")).resolve() == cache.resolve(),
                  "dry-run mounts host HF_CACHE at /root/.cache/huggingface")
            plugin_mount = next((m for m in mounts
                                 if m.get("dst") == "/opt/weightless/plugins"), None)
            check(plugin_mount is not None,
                  "dry-run mounts the plugin tree for steering")
            if plugin_mount is not None:
                check(pathlib.Path(plugin_mount.get("src", "")).resolve() ==
                      (REPO / "plugins").resolve(),
                      "plugin mount source resolves to the repo plugins/ tree",
                      plugin_mount.get("src", ""))
                check(plugin_mount.get("type") == "bind" and
                      "readonly" in plugin_mount.get("_flags", ""),
                      "plugin mount is bind + read-only")
            envs = opt_values(steer_words, "-e")
            check(f"WEIGHTLESS_STEER_PATH={VECTOR_PATH}" in envs,
                  "steering env passes the GLP-39 vector path")
            check("WEIGHTLESS_STEER_ALPHA=1.0" in envs,
                  "steering env defaults alpha to 1.0")
            check(not any(e.startswith("WEIGHTLESS_STEER_LAYERS=") for e in envs),
                  "empty optional layers are not passed")
            ep, image, rest = entrypoint_parts(steer_words)
            check(ep == "bash", "steering uses a bash entrypoint")
            check(image == IMAGE, "steering uses the stock image")
            check(len(rest) >= 4 and rest[0] == "-c",
                  "bash entrypoint passes -c")
            check(len(rest) >= 2 and rest[1] == PLUGIN_INSTALL,
                  "plugin install chains fail-closed into exec vllm \"$@\"",
                  rest[1] if len(rest) > 1 else "")
            check(rest[2:] and rest[2] == "vllm" and rest[3:4] == ["serve"],
                  "bash entrypoint receives the original vllm serve args",
                  str(rest[2:5]))
            steer_serve_args = rest[3:]
            args = serve_arg_map(steer_serve_args)
            check(args.get("model") == MODEL_REPO, "serve model is the canonical model")
            check(args.get("--revision") == MODEL_REVISION,
                  "serve passes the pinned model revision")
            check(args.get("--trust-remote-code") is True,
                  "serve passes --trust-remote-code for the pinned custom tokenizer")
            check(args.get("--tokenizer-mode") == "qwen4",
                  "serve passes --tokenizer-mode qwen4")
            check(args.get("--served-model-name") == SERVED, "served model name")
            check(args.get("--host") == "0.0.0.0" and args.get("--port") == PORT,
                  "serve host/port preserved")
            check(args.get("--max-model-len") == "262144",
                  "262144 context preserved")
            check(args.get("--tensor-parallel-size") == "1",
                  "tensor parallel size stays 1")
            check(args.get("--tool-call-parser") == "qwen4" and
                  args.get("--reasoning-parser") == "qwen4",
                  "qwen4 tool/reasoning parsers preserved")
            check(args.get("--enable-auto-tool-choice") is True and
                  args.get("--enable-prefix-caching") is True and
                  args.get("--enable-prompt-tokens-details") is True and
                  args.get("--trust-remote-code") is True,
                  "stock boolean flags preserved")
            check(args.get("--kv-cache-dtype") == "fp8" and
                  args.get("--attention-config.indexer_kv_dtype") == "fp8",
                  "fp8 KV + indexer KV dtype preserved")
            check(args.get("--max-num-batched-tokens") == "8192" and
                  args.get("--max-num-seqs") == "16" and
                  args.get("--gpu-memory-utilization") == "0.72",
                  "stock batching/memory flags preserved")
            check(args.get("--async-scheduling-depth") == "3",
                  "async scheduling depth preserved")
            try:
                engram_arg = json.loads(str(args.get("--engram-config")))
                spec_arg = json.loads(str(args.get("--speculative-config")))
                check(engram_arg == {"cpu_offload": False},
                      "engram config flag carries the stock JSON")
                check(spec_arg.get("method") == "mtp" and
                      spec_arg.get("num_speculative_tokens") == 2 and
                      spec_arg.get("draft_lm_head_quantization") == "nvfp4",
                      "speculative config flag carries MTP-2 nvfp4")
            except Exception as exc:
                check(False, "dry-run JSON flags parse", str(exc))

        # Optional steering layers are passed only when set.
        cfg_layers = write_config(tdp, cache,
                                  lambda t: set_env_line(t, "WEIGHTLESS_STEER_LAYERS", "10,20,30"))
        r = run_serve(cfg_layers, "--dry-run")
        check(r.returncode == 0 and
              "WEIGHTLESS_STEER_LAYERS=10,20,30" in opt_values(shlex.split(r.stdout), "-e"),
              "configured steering layers are passed to the container", r.stderr)

        # Omitted steering env falls back to the defaults.
        def drop_steering(t):
            t = drop_env_line(t, "WEIGHTLESS_STEER_PATH")
            t = drop_env_line(t, "WEIGHTLESS_STEER_ALPHA")
            t = drop_env_line(t, "WEIGHTLESS_STEER_LAYERS")
            return t
        cfg_default = write_config(tdp, cache, drop_steering)
        r = run_serve(cfg_default, "--dry-run")
        words = shlex.split(r.stdout) if r.returncode == 0 else []
        envs = opt_values(words, "-e")
        check(r.returncode == 0 and
              f"WEIGHTLESS_STEER_PATH={VECTOR_PATH}" in envs and
              "WEIGHTLESS_STEER_ALPHA=1.0" in envs,
              "omitted steering env defaults to GLP-39 path + alpha 1.0",
              r.stderr)

        # Steering disabled -> stock vllm entrypoint, no mounts, no vector.
        cfg_stock = write_config(tdp, cache,
                                 lambda t: set_env_line(t, "WEIGHTLESS_STEER_PATH", ""),
                                 name="env.stock.qwen4")
        r = run_serve(cfg_stock, "--dry-run")
        check(r.returncode == 0, "stock dry-run succeeds without a vector", r.stderr)
        if r.returncode == 0:
            words = shlex.split(r.stdout)
            mounts = [parse_mount(m) for m in opt_values(words, "--mount")]
            check(not any(m.get("dst") == "/opt/weightless/plugins" for m in mounts),
                  "stock mode does not mount the plugin tree")
            envs = opt_values(words, "-e")
            check(not any(e.startswith("WEIGHTLESS_STEER") for e in envs),
                  "stock mode passes no steering env")
            ep, image, rest = entrypoint_parts(words)
            check(ep == "vllm", "stock mode uses the stock vllm entrypoint")
            check(image == IMAGE, "stock mode uses the stock image")
            check(rest and rest[0] == "serve", "stock mode passes serve args directly")
            check(rest == steer_serve_args,
                  "stock and steering modes pass identical serve args")

        # Invalid engram config fails closed before docker.
        cfg_bad = write_config(tdp, cache,
                               lambda t: set_env_line(t, "QWEN4_ENGRAM_CONFIG", "not-json"),
                               name="env.bad.qwen4")
        r = run_serve(cfg_bad, "--dry-run")
        check(r.returncode != 0 and "QWEN4_ENGRAM_CONFIG" in r.stderr,
              "invalid QWEN4_ENGRAM_CONFIG is refused", r.stderr)
        cfg_bad2 = write_config(tdp, cache,
                                lambda t: set_env_line(t, "QWEN4_ENGRAM_CONFIG",
                                                       "'{\"cpu_offload\":\"no\"}'"),
                                name="env.bad2.qwen4")
        r = run_serve(cfg_bad2, "--dry-run")
        check(r.returncode != 0 and "cpu_offload" in r.stderr,
              "non-boolean QWEN4_ENGRAM_CONFIG.cpu_offload is refused", r.stderr)

        # ---- 5. launch behavior against a stub docker --------------------
        # (a) steering requested, vector missing -> refuses, docker untouched.
        stub_bin, log = make_docker_stub(tdp / "missing")
        cfg_steer = write_config(tdp, cache, name="env.missing.qwen4")
        r = run_serve(cfg_steer, path_prefix=stub_bin)
        check(r.returncode != 0 and "missing" in r.stderr,
              "real launch refuses when the GLP-39 vector is absent", r.stderr)
        check(not log.exists() or log.read_text().strip() == "",
              "no docker command runs when the vector is absent",
              log.read_text() if log.exists() else "")

        # (b) steering requested, vector present -> docker run (no removal).
        cache2 = tdp / "hf2"
        cache2.mkdir()
        (cache2 / VECTOR_FILE).write_bytes(b"fake gguf for structural test")
        stub_bin2, log2 = make_docker_stub(tdp / "launch")
        cfg_steer2 = write_config(tdp, cache2, name="env.launch.qwen4")
        r = run_serve(cfg_steer2, path_prefix=stub_bin2)
        log_text = log2.read_text() if log2.exists() else ""
        check(r.returncode == 0, "steered launch invokes docker", r.stderr)
        check("ARG:run" in log_text, "steered launch calls docker run",
              log_text)
        check("ARG:--entrypoint" in log_text and "ARG:bash" in log_text,
              "steered launch uses the bash entrypoint")
        check(PLUGIN_INSTALL in log_text,
              "steered launch passes the fail-closed plugin install script")
        check(f"ARG:WEIGHTLESS_STEER_PATH={VECTOR_PATH}" in log_text,
              "steered launch passes the steering env")
        check("ARG:rm" not in log_text and "ARG:-f" not in log_text,
              "steered launch never removes a container", log_text)

        # (c) existing container -> refuses instead of replacing it.
        stub_bin3, log3 = make_docker_stub(tdp / "exists")
        r = run_serve(cfg_stock, path_prefix=stub_bin3,
                      extra_env={"DOCKER_INSPECT_RC": "0"})
        log3_text = log3.read_text() if log3.exists() else ""
        check(r.returncode != 0 and "already exists" in r.stderr,
              "existing container is refused, not replaced", r.stderr)
        check("ARG:container\nARG:inspect\nARG:qwen4" in log3_text,
              "existence is checked via docker container inspect", log3_text)
        check("ARG:run" not in log3_text, "no docker run after refusal", log3_text)
        check("ARG:rm" not in log3_text, "no docker rm after refusal", log3_text)

        # (d) stock launch (steering disabled) works without the vector.
        stub_bin4, log4 = make_docker_stub(tdp / "stocklaunch")
        r = run_serve(cfg_stock, path_prefix=stub_bin4)
        log4_text = log4.read_text() if log4.exists() else ""
        check(r.returncode == 0, "stock launch invokes docker", r.stderr)
        check("ARG:run" in log4_text and "ARG:--entrypoint\nARG:vllm" in log4_text,
              "stock launch uses the stock vllm entrypoint", log4_text)
        check(PLUGIN_INSTALL not in log4_text,
              "stock launch does not install the plugin", log4_text)
        check("ARG:rm" not in log4_text,
              "default stock launch removes nothing", log4_text)

        # (e) explicit --replace removes the named existing container once,
        #     then launches the replacement.
        stub_bin5, log5 = make_docker_stub(tdp / "replace")
        r = run_serve(cfg_stock, "--replace", path_prefix=stub_bin5,
                      extra_env={"DOCKER_INSPECT_RC": "0"})
        log5_text = log5.read_text() if log5.exists() else ""
        check(r.returncode == 0, "--replace launch succeeds", r.stderr)
        check(log5_text.splitlines().count("ARG:rm") == 1,
              "--replace performs exactly one removal", log5_text)
        check("ARG:rm\nARG:-f\nARG:qwen4\n" in log5_text,
              "--replace removes only the exactly named container", log5_text)
        check("ARG:run" in log5_text,
              "--replace launches the replacement after removal", log5_text)

        # (f) --replace with no existing container must not remove anything.
        stub_bin6, log6 = make_docker_stub(tdp / "replace_none")
        r = run_serve(cfg_stock, "--replace", path_prefix=stub_bin6)
        log6_text = log6.read_text() if log6.exists() else ""
        check(r.returncode == 0 and "ARG:run" in log6_text,
              "--replace launches when no container exists", r.stderr)
        check("ARG:rm" not in log6_text,
              "--replace does not remove when no container exists", log6_text)

        # (g) --replace dry-run still only prints the docker run command.
        r = run_serve(cfg_stock, "--replace", "--dry-run")
        check(r.returncode == 0 and
              shlex.split(r.stdout)[:2] == ["docker", "run"],
              "--replace dry-run prints the launch command only", r.stderr)

    # ---- 6. docs ---------------------------------------------------------
    lane_readme = LANE_README.read_text()
    check("python3 weightless.py serve qwen4" in lane_readme,
          "lane README gives the correct bring-up command")
    check("GLP-39" in lane_readme and VECTOR_REPO in lane_readme,
          "lane README describes GLP-39 and links the vector")
    check("WEIGHTLESS_STEER_PATH=" in lane_readme and "disable" in lane_readme.lower(),
          "lane README explains how to disable steering")
    check("not yet" in lane_readme.lower() and "stock" in lane_readme.lower(),
          "lane README distinguishes stock validation from new GLP integration")
    check("No GLP steering vector exists" not in lane_readme,
          "lane README no longer claims no GLP vector exists")
    for phrase in ("official vLLM image", "GBNetwork", "third-party",
                   "official Qwen", "immutable", "MODEL_REVISION",
                   MODEL_REVISION, VECTOR_REVISION, "--trust-remote-code",
                   "--tokenizer-mode qwen4", "--replace"):
        check(phrase in lane_readme,
              f"lane README documents {phrase!r}")
    lane_flat = " ".join(lane_readme.split()).lower()
    check("trust is limited to the fully pinned checkpoint revision" in lane_flat,
          "lane README limits trust to the fully pinned checkpoint revision")
    check("existing container" in lane_readme and
          "confirmed redeploy" in lane_readme,
          "lane README documents default refusal + wizard-confirmed --replace")
    root_readme = ROOT_README.read_text()
    row = next((line for line in root_readme.splitlines()
                if "**Qwen4-35B-A3B TP=1**" in line), "")
    check(bool(row), "root README lanes table has the Qwen4 row")
    if row:
        check(f"https://huggingface.co/{VECTOR_REPO}" in row,
              "root README row links the published GLP-39 vector")
        check("GLP-39" in row, "root README row names GLP-39")
        check("stock" in row.lower() and "not yet" in row.lower(),
              "root README row distinguishes stock validation from GLP integration")
        for phrase in (MODEL_REPO, "third-party", "official Qwen", "official vLLM image",
                       "immutable", MODEL_REVISION, VECTOR_REVISION,
                       "--trust-remote-code", "--tokenizer-mode qwen4", "--replace"):
            check(phrase in row, f"root README row documents {phrase!r}")
        check("trust is limited to the fully pinned checkpoint revision" in row.lower(),
              "root README row limits trust to the fully pinned checkpoint revision")

    print()
    print("qwen4 lane structure: "
          + ("all checks passed" if not failures else f"{failures} failure(s)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
