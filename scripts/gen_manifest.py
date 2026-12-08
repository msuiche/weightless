#!/usr/bin/env python3
"""Generate the release manifest (and release notes) for a weightless cut.

The manifest is the release's identity record: what version, which commit,
and an index of the published GLP vector repos this release is documented
against. Artifact hashes are computed from the files actually present —
a field this script cannot verify is omitted, never estimated (a missing
hash is honest; a wrong one is a supply-chain lie).

Usage:
    python3 scripts/gen_manifest.py [--artifacts DIR] [--notes-out FILE]
                                    [--out manifest.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VECTOR_LINK_RE = re.compile(r"`(msuiche/[^`]+?)`\]\(https://huggingface\.co/msuiche/[^)]+\)")


def read_version() -> str:
    try:
        with open(os.path.join(HERE, "VERSION")) as f:
            return f.read().strip()
    except OSError:
        return "0+unknown"


def git_sha() -> str:
    try:
        r = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vector_catalog() -> list:
    """Published GLP vector repos, indexed from docs/VECTORS.md.

    Only repo ids and their GLP designation are extracted — the prose around
    them is human narrative, and a regex mis-parse would fabricate a pin.
    """
    path = os.path.join(HERE, "docs", "VECTORS.md")
    try:
        with open(path) as f:
            text = f.read()
    except OSError:
        return []
    out, seen = [], set()
    for m in VECTOR_LINK_RE.finditer(text):
        repo = m.group(1)
        if repo in seen:
            continue
        seen.add(repo)
        glp = re.search(r"(GLP-\d+)", repo)
        out.append({"repo": repo, "glp": glp.group(1) if glp else None})
    return out


def release_notes(version: str, sha: str) -> str:
    """The newest dated section of CHANGELOG.md, headed by the release id."""
    path = os.path.join(HERE, "CHANGELOG.md")
    body = ""
    try:
        with open(path) as f:
            text = f.read()
        m = re.search(r"^## .+$", text, re.M)
        if m:
            nxt = re.search(r"^## .+$", text[m.end():], re.M)
            body = text[m.start():m.end() + nxt.start()] if nxt else text[m.start():]
    except OSError:
        pass
    return f"weightless {version} (commit {sha[:12]})\n\n{body.strip()}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="manifest.json")
    ap.add_argument("--artifacts", default=None,
                    help="directory of release artifacts to hash into the manifest")
    ap.add_argument("--notes-out", default=None,
                    help="write release notes (newest CHANGELOG section) here")
    args = ap.parse_args()

    version, sha = read_version(), git_sha()
    manifest = {
        "name": "weightless",
        "version": version,
        "git_sha": sha,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vectors": vector_catalog(),
    }
    if args.artifacts:
        artifacts = {}
        for name in sorted(os.listdir(args.artifacts)):
            p = os.path.join(args.artifacts, name)
            if os.path.isfile(p):
                artifacts[name] = {"sha256": file_sha256(p),
                                   "bytes": os.path.getsize(p)}
        manifest["artifacts"] = artifacts

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(out + ".sha256", "w") as f:
        f.write(f"{file_sha256(out)}  {os.path.basename(out)}\n")

    if args.notes_out:
        with open(args.notes_out, "w") as f:
            f.write(release_notes(version, sha))

    print(f"manifest: {out} ({len(manifest['vectors'])} vector repos indexed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
