#!/usr/bin/env python3
"""Statistical comparison of two channel runs (ELMM output directories):
Re_tau time series and horizontally averaged mean/averaged velocity profiles.

Usage: compare_stats.py [--precision sp|dp] DIR_A DIR_B
(--precision: working precision of the runs, which the time series are stored in)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_vtk import read_vtk


def series(d, dtype):
    t = np.fromfile(os.path.join(d, "times.unf"), dtype)
    r = np.fromfile(os.path.join(d, "Retau.unf"), dtype).reshape(-1, 2)
    return t, r[:, 1]


def profile(d, name, key):
    dims, coords, f = read_vtk(os.path.join(d, name))
    a = f[key].reshape(dims[::-1])
    return coords[2], a.mean(axis=(1, 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--precision", choices=("sp", "dp"), default="sp")
    args = ap.parse_args()
    a, b = args.a, args.b
    dtype = "<f4" if args.precision == "sp" else "<f8"
    ta, ua = series(a, dtype)
    tb, ub = series(b, dtype)
    print(f"steps: A {len(ta) - 1}, B {len(tb) - 1}")
    for t0 in (0, 1, 5, 10, 20, 30, 40, 50):
        ia, ib = np.searchsorted(ta, t0), np.searchsorted(tb, t0)
        ia, ib = min(ia, len(ta) - 1), min(ib, len(tb) - 1)
        print(f"  t={t0:5.1f}: u*  A {ua[ia]:.5f}  B {ub[ib]:.5f}  ({100 * (ub[ib] / ua[ia] - 1):+.2f} %)")
    for lo, hi in ((10, 20), (20, 30), (30, 40), (40, 50)):
        ma = ua[(ta >= lo) & (ta <= hi)].mean()
        mb = ub[(tb >= lo) & (tb <= hi)].mean()
        print(f"  mean u* over [{lo},{hi}]: A {ma:.5f}  B {mb:.5f}  ({100 * (mb / ma - 1):+.2f} %)")
    for name, key in (("Uavg.vtk", "U"), ("U.vtk", "U")):
        if os.path.exists(os.path.join(a, name)) and os.path.exists(os.path.join(b, name)):
            z, pa = profile(a, name, key)
            _, pb = profile(b, name, key)
            print(f"{name} horizontally averaged profile (z, A, B):")
            nz = len(z)
            for k in sorted({0, 1, 3, 7, nz // 4, nz // 2, 3 * nz // 4, nz - 4, nz - 1} & set(range(nz))):
                print(f"   {z[k]:7.4f}  {pa[k]:8.5f}  {pb[k]:8.5f}")
            print(f"   max |A-B| / max|A| = {np.abs(pa - pb).max() / np.abs(pa).max():.3e}")


if __name__ == "__main__":
    main()
