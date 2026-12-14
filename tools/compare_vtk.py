#!/usr/bin/env python3
"""Compare ELMM legacy-VTK outputs (RECTILINEAR_GRID, BINARY, big-endian float32).

Usage: compare_vtk.py [--precision sp|dp] <dir_or_file_A> <dir_or_file_B> [files...]
With directories, compares the common files (default: out.vtk U.vtk V.vtk W.vtk
frame-*-0.vtk) and the time series (times.unf, Retau.unf), which are in the
working precision of the run (--precision, default sp).
"""

import argparse
import os
import re

import numpy as np


def read_vtk(path):
    with open(path, "rb") as f:
        data = f.read()
    pos = 0

    def line():
        nonlocal pos
        e = data.index(b"\n", pos)
        s = data[pos:e].decode("ascii", "replace")
        pos = e + 1
        return s

    for _ in range(4):
        line()
    dims = [int(x) for x in line().split()[1:4]]
    coords = []
    for _ in range(3):
        n = int(line().split()[1])
        coords.append(np.frombuffer(data, ">f4", n, pos).astype(np.float64))
        pos += 4 * n + 1
    npts = int(line().split()[1])
    fields = {}
    while pos < len(data):
        hdr = line().strip()
        if not hdr:
            continue
        kind, name = hdr.split()[:2]
        if kind == "SCALARS":
            line()  # LOOKUP_TABLE
            arr = np.frombuffer(data, ">f4", npts, pos)
            pos += 4 * npts + 1
        elif kind == "VECTORS":
            arr = np.frombuffer(data, ">f4", 3 * npts, pos).reshape(npts, 3)
            pos += 12 * npts + 1
        else:
            raise ValueError(f"unknown block {hdr!r} in {path}")
        fields[name] = arr.astype(np.float64)
    return dims, coords, fields


def compare_file(a, b):
    da, ca, fa = read_vtk(a)
    db, cb, fb = read_vtk(b)
    name = os.path.basename(a)
    if da != db:
        print(f"{name}: DIMENSIONS differ {da} vs {db}")
        return
    cdiff = max(np.max(np.abs(x - y)) for x, y in zip(ca, cb, strict=True))
    print(f"{name}: dims {da}, max coordinate diff {cdiff:.2e}")
    for k in fa:
        if k not in fb:
            print(f"  {k}: missing in B")
            continue
        x, y = fa[k], fb[k]
        d = np.abs(x - y)
        scale = np.max(np.abs(x)) or 1.0
        rel_l2 = np.linalg.norm(x - y) / (np.linalg.norm(x) or 1.0)
        print(
            f"  {k:6s} max|A| {scale:10.4e}  max|A-B| {d.max():10.4e}  rel.max {d.max() / scale:9.2e}"
            f"  rel.L2 {rel_l2:9.2e}"
        )


def compare_series(a, b, name, width, dtype="<f4"):
    x = np.fromfile(a, dtype).reshape(-1, width)
    y = np.fromfile(b, dtype).reshape(-1, width)
    n = min(len(x), len(y))
    print(f"{name}: {len(x)} vs {len(y)} samples")
    if n:
        d = np.abs(x[:n] - y[:n]) / np.maximum(np.abs(x[:n]), 1e-30)
        print(f"  max rel diff over common samples: {d.max():.3e}; last A {x[n - 1]} B {y[n - 1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--precision", choices=("sp", "dp"), default="sp")
    args = ap.parse_args()
    a, b = args.a, args.b
    dtype = "<f4" if args.precision == "sp" else "<f8"
    if os.path.isdir(a):
        frames = sorted(f for f in os.listdir(a) if re.match(r"frame-.*-0\.vtk", f))
        names = args.files or ["out.vtk", "U.vtk", "V.vtk", "W.vtk", *frames]
        for n in names:
            if os.path.exists(os.path.join(b, n)):
                compare_file(os.path.join(a, n), os.path.join(b, n))
            else:
                print(f"{n}: missing in {b}")
        for n, w in (("times.unf", 1), ("Retau.unf", 2)):
            if os.path.exists(os.path.join(a, n)) and os.path.exists(os.path.join(b, n)):
                compare_series(os.path.join(a, n), os.path.join(b, n), n, w, dtype)
    else:
        compare_file(a, b)


if __name__ == "__main__":
    main()
