#!/usr/bin/env python3
"""Byte-for-byte regression of elmm-gpu's outputs, for changes that must leave them alone.

Usage:
  golden.py cases BINARY DIR    write the case variants into DIR (once, with any build)
  golden.py run BINARY CASES OUT  run every variant of CASES; OUT/manifest.json holds the
                                hash of each output file and the node counts of the CUDA graphs
  golden.py diff A B            compare the manifests of two runs; exit status 1 if they differ

The variants are the cases in cases/ and tests/cases, 20 steps each: as they are ("plain"),
and with time averages, frames and profiles due within those steps ("outs"), their times set
from the case's typical dt, which BINARY measures. Run the same variants with a build of the
base commit (e.g. in `git worktree add`) and of the change, then diff the two manifests.

The graph node counts come from libelmm_graph_nodes.so (built with elmm-gpu, preloaded);
without it the manifests hold no counts.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCES = [REPO / "cases" / n for n in ("channel", "cbl", "diplos", "horseshoe")]
STEPS = 20
BATCH = 7  # several drains per run


def make_case(src, dst):
    subprocess.run(
        [sys.executable, "-I", str(REPO / "tools" / "make_case.py"), str(src), str(dst), "--steps", str(STEPS)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    shutil.rmtree(dst / "output", ignore_errors=True)


def typical_dt(binary, case):
    """The median dt of the variant's steps."""
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run(
            [binary, "-c", str(case), "-o", out, "--no-output"], check=True, capture_output=True, text=True
        )
    dts = [float(m.group(1)) for m in re.finditer(r"dt:\s*([0-9.eE+-]+)", r.stdout)]
    return dts[len(dts) // 2]


def set_get_value(path, marker, value):
    """Replaces the value that follows the comment line holding `marker` in an ELMM "get" file."""
    lines = path.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if marker in line:
            j = i + 1
            while lines[j].lstrip().startswith("!"):
                j += 1
            lines[j] = value + "\n"
            path.write_text("".join(lines))
            return
    raise RuntimeError(f"{marker!r} not in {path}")


def outputs_due(case, dt):
    """Time averages from step 3 to 15, frames every 2.5 steps, profiles every 2.5 and 6 steps."""
    set_get_value(case / "main.conf", "time when to start averaging", repr(3 * dt))
    set_get_value(case / "main.conf", "time when to stop averaging", repr(15 * dt))
    number = r"[0-9.eE+-]+"
    frames = case / "frames.conf"
    if frames.exists():
        text = re.sub(rf"interval\s*=\s*{number}", f"interval = {2.5 * dt!r}", frames.read_text())
        frames.write_text(re.sub(rf"\bstart\s*=\s*{number}", "start = 0", text))
    profiles = case / "profiles.conf"
    if profiles.exists():
        text = profiles.read_text()
        for obj, every in (("instantaneous_profiles", 2.5), ("running_average_profiles", 6)):
            text = re.sub(
                rf"({obj}\([^)]*?)interval\s*=\s*{number}", rf"\g<1>interval = {every * dt!r}", text, flags=re.S
            )
        profiles.write_text(text)


def cmd_cases(binary, out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    for src in SOURCES + sorted(p for p in (REPO / "tests" / "cases").iterdir() if p.is_dir()):
        make_case(src, out / f"{src.name}-plain")
        make_case(src, out / f"{src.name}-outs")
        outputs_due(out / f"{src.name}-outs", typical_dt(binary, out / f"{src.name}-plain"))


def hash_tree(d):
    return {
        str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()
    }


def cmd_run(binary, cases, out):
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shim = Path(binary).resolve().parent.parent / "libelmm_graph_nodes.so"
    env = dict(os.environ, LD_PRELOAD=str(shim)) if shim.exists() else dict(os.environ)
    if not shim.exists():
        print(f"no {shim}: the manifest holds no graph node counts", file=sys.stderr)
    manifest = {}
    for case in sorted(Path(cases).iterdir()):
        run_dir = out / case.name
        r = subprocess.run(
            [binary, "-c", str(case), "-o", str(run_dir), "-q", "-b", str(BATCH)],
            capture_output=True,
            text=True,
            env=env,
        )
        (out / f"{case.name}.log").write_text(r.stdout + r.stderr)
        nodes = [int(n) for n in re.findall(r"\[graph nodes\] (\d+)", r.stderr)]
        files = hash_tree(run_dir) if run_dir.exists() else {}
        manifest[case.name] = {"exit": r.returncode, "nodes": nodes, "files": files}
        print(f"{case.name}: exit {r.returncode}, {len(files)} files, graph nodes {nodes}", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))


def differences(a, b):
    """The differences between two manifests, one line each."""
    lines = []
    for case in sorted(set(a) | set(b)):
        if case not in a or case not in b:
            lines.append(f"{case}: only in {'B' if case not in a else 'A'}")
            continue
        ca, cb = a[case], b[case]
        if ca["exit"] != cb["exit"]:
            lines.append(f"{case}: exit status {ca['exit']} vs {cb['exit']}")
        if ca["nodes"] != cb["nodes"]:
            lines.append(f"{case}: graph nodes {ca['nodes']} vs {cb['nodes']}")
        for f in sorted(set(ca["files"]) | set(cb["files"])):
            if f not in cb["files"] or f not in ca["files"]:
                lines.append(f"{case}: {f} only in {'A' if f not in cb['files'] else 'B'}")
            elif ca["files"][f] != cb["files"][f]:
                lines.append(f"{case}: {f} differs")
    return lines


def cmd_diff(a, b):
    ma = json.loads((Path(a) / "manifest.json").read_text())
    mb = json.loads((Path(b) / "manifest.json").read_text())
    lines = differences(ma, mb)
    print("\n".join(lines))
    files = sum(len(c["files"]) for c in ma.values())
    print(f"{'IDENTICAL' if not lines else 'DIFFERENT'}: {len(ma)} runs, {files} files, {len(lines)} differences")
    return 1 if lines else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cases")
    p.add_argument("binary")
    p.add_argument("dir")
    p = sub.add_parser("run")
    p.add_argument("binary")
    p.add_argument("cases")
    p.add_argument("out")
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    args = parser.parse_args()
    if args.command == "cases":
        cmd_cases(args.binary, args.dir)
    elif args.command == "run":
        cmd_run(args.binary, args.cases, args.out)
    else:
        sys.exit(cmd_diff(args.a, args.b))


if __name__ == "__main__":
    main()
