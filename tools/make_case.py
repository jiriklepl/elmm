#!/usr/bin/env python3
"""Copy an ELMM case directory and apply overrides.

Usage: make_case.py SRC DST [--grid NXxNYxNZ] [--steps N] [--end-time T]

DST must not exist or be empty, so that no file of another case is mixed in.
--grid      replaces the cell counts in grid.conf (domain size is kept)
--steps     sets time_stepping%max_number_of_time_steps
--end-time  sets time_stepping%end_time
"""

import argparse
import re
import shutil
from pathlib import Path


def value_lines(lines):
    """Indices of the value lines of an ELMM "get" file, found as ELMM reads them: each value
    follows two skipped records, and blank records before it are skipped too."""
    out, pos = [], -1
    while True:
        pos += 3  # read(unit, fmt='(/)') skips two records, the value is on the third
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        if pos >= len(lines):
            return out
        out.append(pos)


def set_grid(path: Path, grid):
    lines = path.read_text().split("\n")
    values = value_lines(lines)
    # order: x/y/z grid from file, x0, y0, z0, lx, ly, lz, nx, ny, nz
    if len(values) < 12:
        raise SystemExit(f"unexpected layout of {path}")
    for idx, n in zip(values[9:12], grid, strict=True):
        lines[idx] = str(n)
    path.write_text("\n".join(lines))


def set_field(text, obj, key, value):
    """Sets field `key` of the tree object `obj` (an ELMM .conf text) to `value`.

    Replaces the value of every assignment of the field outside comments (ELMM takes the
    last one), and keeps everything else on its line; adds the field after "obj(" if no
    assignment is active."""
    assign = re.compile(rf"(?<![\w%])({re.escape(key)}\s*=\s*)([^,()\s!#]+)")
    lines = text.split("\n")
    found = False
    for i, line in enumerate(lines):
        cut = min((p for p in (line.find("!"), line.find("#")) if p >= 0), default=len(line))
        code, n = assign.subn(lambda m: m.group(1) + str(value), line[:cut])
        if n:
            lines[i] = code + line[cut:]
            found = True
    if found:
        return "\n".join(lines)
    opening = re.compile(rf"(?<![\w%]){re.escape(obj)}\s*\(")
    for i, line in enumerate(lines):
        cut = min((p for p in (line.find("!"), line.find("#")) if p >= 0), default=len(line))
        m = opening.search(line[:cut])
        if m:
            lines[i] = line[: m.end()] + f"{key} = {value}, " + line[m.end() :]
            return "\n".join(lines)
    raise SystemExit(f"no {obj}( ... ) object to set {key} in")


def set_time_stepping(path: Path, steps, end_time):
    text = path.read_text()
    for key, val in (("max_number_of_time_steps", steps), ("end_time", end_time)):
        if val is not None:
            text = set_field(text, "time_stepping", key, val)
    path.write_text(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--grid", help="NXxNYxNZ (or NX,NY,NZ)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--end-time", type=float)
    a = ap.parse_args(argv)

    src, dst = Path(a.src), Path(a.dst)
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
        raise SystemExit(f"make_case.py: {dst} exists and is not an empty directory; give a new one")
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.conf"):
        shutil.copy(f, dst / f.name)
    if (src / "input").is_dir():  # obstacle geometry etc., referenced relative to the case
        shutil.copytree(src / "input", dst / "input", dirs_exist_ok=True)
    if a.grid:
        grid = [int(x) for x in re.split(r"[x,]", a.grid)]
        if len(grid) != 3 or min(grid) < 8:
            raise SystemExit("--grid needs three cell counts >= 8, e.g. 256x256x64")
        set_grid(dst / "grid.conf", grid)
    if a.steps is not None or a.end_time is not None:
        set_time_stepping(dst / "time_stepping.conf", a.steps, a.end_time)


if __name__ == "__main__":
    main()
