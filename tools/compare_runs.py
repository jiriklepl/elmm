#!/usr/bin/env python3
"""Compare a Fortran ELMM run with an elmm-gpu run of the same case.

Writes a JSON report and prints a summary: time-loop timings and speedup,
step counts, and the relative L2 / max errors of all output fields and
time series. A comparison passes when both runs took the same number of
steps, every field's relative L2 error is finite and within --tolerance
(default 1 %), and the time series have the same number of samples and no
NaN that only one of the runs has.

Usage: compare_runs.py --ref DIR --gpu DIR --ref-logs LOG... --gpu-logs LOG...
                       --precision sp|dp [--tolerance 0.01] [--json report.json]
"""

import argparse
import json
import math
import os
import re
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_vtk import read_vtk

LOOP_RE = re.compile(r"Total wall clock time for time steps:\s*([0-9.Ee+-]+)")


def read_text(path):
    """Whole file as text (logs may contain non-UTF-8 bytes)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def loop_time(log):
    """Seconds spent in the time loop, as printed by both programs."""
    m = LOOP_RE.search(read_text(log))
    return float(m.group(1)) if m else None


def step_count(log):
    """Number of time steps taken."""
    text = read_text(log)
    m = re.search(r"\((\d+) steps", text)  # elmm-gpu summary line
    if m:
        return int(m.group(1))
    return len(re.findall(r"^\s*tstep:", text, flags=re.MULTILINE))  # ELMM prints one line per step


def field_errors(ref_file, gpu_file):
    """Relative L2 and max errors of every field of a VTK file."""
    dr, _, fr = read_vtk(ref_file)
    dg, _, fg = read_vtk(gpu_file)
    if dr != dg:
        return {"error": f"dimensions differ: {dr} vs {dg}"}
    out = {}
    for name, x in fr.items():
        if name not in fg:
            out[name] = {"error": "missing in GPU output"}
            continue
        y = fg[name]
        norm = np.linalg.norm(x)
        out[name] = {
            "rel_l2": float(np.linalg.norm(x - y) / norm) if norm > 0 else float(np.linalg.norm(y)),
            "max_abs": float(np.max(np.abs(x - y))),
            "max_ref": float(np.max(np.abs(x))),
        }
    return out


def series_errors(ref_file, gpu_file, dtype, width):
    """Sample counts and max relative difference of a time-series file."""
    x = np.fromfile(ref_file, dtype).reshape(-1, width)
    y = np.fromfile(gpu_file, dtype).reshape(-1, width)
    n = min(len(x), len(y))
    res = {"samples_ref": len(x), "samples_gpu": len(y)}
    if n:
        # NaN in both at the same place agrees (e.g. theta* = -flux/u* without wall points
        # at the bottom, 0/0 in ELMM as well); NaN on one side only makes max_rel NaN
        xs, ys = x[:n], y[:n]
        same = (xs == ys) | (np.isnan(xs) & np.isnan(ys))
        with np.errstate(invalid="ignore"):
            d = np.where(same, 0.0, np.abs(xs - ys) / np.maximum(np.abs(xs), 1e-30))
        res["max_rel"] = float(d.max())
        res["last_ref"] = x[n - 1].tolist()
        res["last_gpu"] = y[n - 1].tolist()
    return res


def finite_json(x):
    """The report with NaN and infinities as strings (standard JSON has no such numbers)."""
    if isinstance(x, dict):
        return {k: finite_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite_json(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="output directory of the Fortran run")
    ap.add_argument("--gpu", required=True, help="output directory of the GPU run")
    ap.add_argument("--ref-logs", nargs="+", required=True)
    ap.add_argument("--gpu-logs", nargs="+", required=True)
    ap.add_argument("--precision", choices=("sp", "dp"), default="sp")
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--json")
    ap.add_argument("--meta", default="{}", help="extra JSON object stored in the report")
    a = ap.parse_args()

    rep = {"meta": json.loads(a.meta), "precision": a.precision, "tolerance": a.tolerance}
    t_ref = [loop_time(f) for f in a.ref_logs]
    t_gpu = [loop_time(f) for f in a.gpu_logs]
    steps_ref, steps_gpu = step_count(a.ref_logs[0]), step_count(a.gpu_logs[0])
    rep["timing"] = {"ref_loop_s": t_ref, "gpu_loop_s": t_gpu}
    if all(t is not None for t in t_ref + t_gpu):
        mr, mg = statistics.median(t_ref), statistics.median(t_gpu)
        rep["timing"].update(
            ref_median_s=mr,
            gpu_median_s=mg,
            loop_speedup=mr / mg if mg > 0 else None,
            ref_ms_per_step=1e3 * mr / max(steps_ref, 1),
            gpu_ms_per_step=1e3 * mg / max(steps_gpu, 1),
        )
    rep["steps"] = {"ref": steps_ref, "gpu": steps_gpu}

    fields = {}
    optional = (
        "scalars.vtk",
        "avg.vtk",
        "Uavg.vtk",
        "Vavg.vtk",
        "Wavg.vtk",
        "Urms.vtk",
        "Vrms.vtk",
        "Wrms.vtk",
        "Urms_sgs.vtk",
        "Vrms_sgs.vtk",
        "Wrms_sgs.vtk",
        "scalars_avg.vtk",
        "scalflu.vtk",
        "scalflv.vtk",
        "scalflw.vtk",
    )
    for name in ("out.vtk", "U.vtk", "V.vtk", "W.vtk", *optional):
        r, g = os.path.join(a.ref, name), os.path.join(a.gpu, name)
        if os.path.exists(r) and os.path.exists(g):
            fields[name] = field_errors(r, g)
        elif name not in optional or os.path.exists(r) or os.path.exists(g):
            fields[name] = {"error": "missing output"}
    rep["fields"] = fields
    dtype = "<f4" if a.precision == "sp" else "<f8"
    series = {}
    n_times = (
        os.path.getsize(os.path.join(a.ref, "times.unf")) // np.dtype(dtype).itemsize
        if os.path.exists(os.path.join(a.ref, "times.unf"))
        else 0
    )
    for name, width in (
        ("times.unf", 1),
        ("Retau.unf", 2),
        ("tflux.unf", 2),
        ("mflux.unf", 2),
        ("scalsumtime.unf", None),
    ):
        r, g = os.path.join(a.ref, name), os.path.join(a.gpu, name)
        if os.path.exists(r) and os.path.exists(g):
            if width is None:  # one column per passive scalar
                width = max(1, os.path.getsize(r) // np.dtype(dtype).itemsize // max(n_times, 1))
            series[name] = series_errors(r, g, dtype, width)
    rep["time_series"] = series

    # any missing output, dimension mismatch or NaN counts as an infinite error
    # (max() would skip a NaN that is not the first element)
    errs = [e.get("rel_l2", np.inf) if isinstance(e, dict) else np.inf for f in fields.values() for e in f.values()]
    worst = max((np.inf if math.isnan(e) else e for e in errs), default=np.inf)
    rep["worst_rel_l2"] = float(worst)
    series_ok = all(
        s["samples_ref"] == s["samples_gpu"] and math.isfinite(s.get("max_rel", 0.0)) for s in series.values()
    )
    rep["passed"] = bool(steps_ref == steps_gpu and worst <= a.tolerance and series_ok)

    # ---- summary ----
    print(f"steps: Fortran {steps_ref}, GPU {steps_gpu}")
    tm = rep["timing"]
    if "loop_speedup" in tm:
        print(
            f"time loop: Fortran {tm['ref_median_s']:.3f} s ({tm['ref_ms_per_step']:.2f} ms/step), "
            f"GPU {tm['gpu_median_s']:.3f} s ({tm['gpu_ms_per_step']:.3f} ms/step), "
            f"speedup {tm['loop_speedup']:.1f}x"
        )
    for fname, errs in fields.items():
        for comp, e in errs.items():
            if isinstance(e, dict) and "rel_l2" in e:
                print(
                    f"  {fname:8s} {comp:13s} rel.L2 {e['rel_l2']:9.2e}  max|diff| {e['max_abs']:9.2e}"
                    f"  (max|ref| {e['max_ref']:.3e})"
                )
            else:
                print(f"  {fname:8s} {comp}: {e}")
    for name, s in series.items():
        max_rel = s.get("max_rel", float("nan"))
        print(f"  {name}: samples {s['samples_ref']} vs {s['samples_gpu']}, max rel diff {max_rel:.2e}")
    if not series_ok:
        print("  time series differ in their sample counts or contain non-finite differences")
    print(f"result: {'PASS' if rep['passed'] else 'FAIL'} (worst rel.L2 {worst:.2e}, tolerance {a.tolerance:g})")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(finite_json(rep), f, indent=2, allow_nan=False)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
