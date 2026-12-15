#!/usr/bin/env python3
"""Compare a Fortran ELMM run with an elmm-gpu run of the same case.

Writes a JSON report and prints a summary: time-loop timings and speedup, step
counts, and the errors of the final output fields and of the time series.

The comparison passes when none of these fails (each failure is listed, with its
reason, under "failures" in the report):
  - every log is complete: no divergence, no clock-time stop, no runtime error,
    and the time-loop summary is there;
  - all runs took the same number of steps;
  - the same VTK files exist on both sides (out.vtk, U/V/W.vtk and the optional
    averages and scalar outputs), with the same dimensions, coordinates and arrays;
  - every array has its non-finite values at the same places, and a relative L2
    error of the finite values within --tolerance (default 1 %); an array that is
    zero in the reference is compared by the L2 norm of the GPU values instead;
  - times.unf exists on both sides, both have the same number of samples, and
    the times differ by at most --time-tolerance (relative, default 1e-3);
  - every other time series (Retau, tflux, mflux, scalsumtime) exists on both
    sides or on neither, holds one record per sample, and has its NaN at the same
    places (theta* = -flux/u* is 0/0 in both codes without wall points). Their
    values are informational, unless --series-tolerance is given.
Not compared: frames (frame-*.vtk) and vertical profiles.

Timings: medians over the repetitions; the speedup is reported (null in the
JSON report, n/a in the summary) only when every run is complete and all took
the same number of steps.

Usage: compare_runs.py --ref DIR --gpu DIR --ref-logs LOG... --gpu-logs LOG...
                       --precision sp|dp [--tolerance 0.01] [--time-tolerance 1e-3]
                       [--series-tolerance X] [--json report.json]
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
# messages of an incomplete run (ELMM prints a divergence, or a STOP message, and exits with 0)
INCOMPLETE = tuple(
    (re.compile(pattern, re.MULTILINE), reason)
    for pattern, reason in (
        (r"Solution diverged", "the solution diverged"),
        (r"Maximum clock time exceeded", "stopped by the clock time limit"),
        (r"^\s*(ERROR )?STOP\b", "stopped (Fortran STOP)"),
        (r"Fortran runtime error", "Fortran runtime error"),
        (r"Error termination", "error termination"),
        (r"Program received signal", "crashed"),
        (r"^Error:", "error message"),
    )
)
REQUIRED_FIELDS = ("out.vtk", "U.vtk", "V.vtk", "W.vtk")
OPTIONAL_FIELDS = (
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
# name, values per sample (None: one per passive scalar)
SERIES = (("Retau.unf", 2), ("tflux.unf", 2), ("mflux.unf", 2), ("scalsumtime.unf", None))


def read_text(path):
    """Whole file as text (logs may contain non-UTF-8 bytes)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def log_info(path):
    """Loop time, step count and the reasons why the run is incomplete."""
    text = read_text(path)
    m = LOOP_RE.search(text)
    loop = float(m.group(1)) if m else None
    s = re.search(r"\((\d+) steps", text)  # elmm-gpu summary line
    # ELMM prints one line per step
    steps = int(s.group(1)) if s else len(re.findall(r"^\s*tstep:", text, flags=re.MULTILINE))
    problems = [reason for pattern, reason in INCOMPLETE if pattern.search(text)]
    if loop is None and steps > 0 and not problems:  # ELMM prints no summary without steps
        problems.append("no time-loop summary")
    return {"log": path, "loop_s": loop, "steps": steps, "problems": problems}


def array_errors(x, y):
    """Errors of one array: finite values compared, non-finite ones must coincide."""
    if x.shape != y.shape:
        return {"error": f"shapes differ: {x.shape} vs {y.shape}"}
    fx, fy = np.isfinite(x), np.isfinite(y)
    same_nonfinite = (x == y) | (np.isnan(x) & np.isnan(y))
    res = {"nonfinite_ref": int(np.count_nonzero(~fx)), "nonfinite_gpu": int(np.count_nonzero(~fy))}
    if np.any((~fx | ~fy) & ~same_nonfinite):
        res["error"] = "non-finite values differ"
        return res
    both = fx & fy
    xs, ys = x[both], y[both]
    norm = float(np.linalg.norm(xs))
    diff = float(np.linalg.norm(xs - ys))
    res["rel_l2"] = diff / norm if norm > 0 else diff  # absolute where the reference is zero
    res["max_abs"] = float(np.max(np.abs(xs - ys))) if xs.size else 0.0
    res["max_ref"] = float(np.max(np.abs(xs))) if xs.size else 0.0
    return res


def field_errors(ref_file, gpu_file):
    """Errors of every array of a VTK file, after checking its grid."""
    dr, cr, fr = read_vtk(ref_file)
    dg, cg, fg = read_vtk(gpu_file)
    if dr != dg:
        return {"error": f"dimensions differ: {dr} vs {dg}"}
    for axis, (a, b) in enumerate(zip(cr, cg, strict=True)):
        if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=1e-6 * max(1.0, float(np.max(np.abs(a))))):
            return {"error": f"{'xyz'[axis]} coordinates differ"}
    if list(fr) != list(fg):
        return {"error": f"arrays differ: {list(fr)} vs {list(fg)}"}
    return {name: array_errors(x, fg[name]) for name, x in fr.items()}


def series_errors(ref_file, gpu_file, dtype, width, samples):
    """Sample counts and the largest relative difference of a time series."""
    res = {}
    if os.path.getsize(ref_file) == 0 and os.path.getsize(gpu_file) == 0:
        return {"samples_ref": 0, "samples_gpu": 0, "note": "empty in both (created, never written)"}
    data = []
    for side, path in (("ref", ref_file), ("gpu", gpu_file)):
        v = np.fromfile(path, dtype)
        w = width if width is not None else (len(v) // samples[side] if samples[side] else 1)
        if w < 1 or len(v) % w or (samples[side] is not None and len(v) // w != samples[side]):
            res["error"] = f"{side}: {len(v)} values are not one record of {w} per sample of times.unf"
            return res
        res[f"samples_{side}"] = len(v) // w
        data.append(v.reshape(-1, w))
    x, y = data
    if x.shape != y.shape:
        res["error"] = f"shapes differ: {x.shape} vs {y.shape}"
        return res
    if x.size:
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        if np.any(~same & ~(np.isfinite(x) & np.isfinite(y))):
            res["error"] = "non-finite values differ"
            return res
        with np.errstate(invalid="ignore"):
            d = np.where(same, 0.0, np.abs(x - y) / np.maximum(np.abs(x), 1e-30))
        res["max_rel"] = float(d.max())
        res["last_ref"] = x[-1].tolist()
        res["last_gpu"] = y[-1].tolist()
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


def timing(ref_logs, gpu_logs):
    """Medians over the repetitions; the speedup only for complete runs of equal length."""
    t = {"ref_loop_s": [r["loop_s"] for r in ref_logs], "gpu_loop_s": [g["loop_s"] for g in gpu_logs]}
    t["loop_speedup"] = None
    runs = ref_logs + gpu_logs
    steps = {r["steps"] for r in runs}
    if any(r["problems"] or r["loop_s"] is None for r in runs):
        t["note"] = "not every run is complete"
        return t
    if len(steps) != 1:
        t["note"] = "the runs took different numbers of steps"
        return t
    n = max(steps.pop(), 1)
    mr, mg = statistics.median(t["ref_loop_s"]), statistics.median(t["gpu_loop_s"])
    t.update(ref_median_s=mr, gpu_median_s=mg, ref_ms_per_step=1e3 * mr / n, gpu_ms_per_step=1e3 * mg / n)
    if mg > 0:
        t["loop_speedup"] = mr / mg
    else:
        t["note"] = "the GPU time loop took no measurable time"
    return t


def compare(a):
    """The report of a comparison (a: parsed arguments)."""
    rep = {"meta": json.loads(a.meta), "precision": a.precision, "tolerance": a.tolerance}
    rep["time_tolerance"] = a.time_tolerance
    rep["series_tolerance"] = a.series_tolerance
    rep["not_compared"] = ["frames", "vertical profiles"]
    failures = []
    ref_logs = [log_info(f) for f in a.ref_logs]
    gpu_logs = [log_info(f) for f in a.gpu_logs]
    for r in ref_logs + gpu_logs:
        failures += [f"{r['log']}: {p}" for p in r["problems"]]
    rep["timing"] = timing(ref_logs, gpu_logs)
    rep["steps"] = {"ref": [r["steps"] for r in ref_logs], "gpu": [g["steps"] for g in gpu_logs]}
    if len(set(rep["steps"]["ref"] + rep["steps"]["gpu"])) != 1:
        failures.append(f"step counts differ: {rep['steps']}")

    fields = {}
    for name in REQUIRED_FIELDS + OPTIONAL_FIELDS:
        r, g = os.path.join(a.ref, name), os.path.join(a.gpu, name)
        if os.path.exists(r) and os.path.exists(g):
            fields[name] = field_errors(r, g)
        elif os.path.exists(r) or os.path.exists(g) or name in REQUIRED_FIELDS:
            where = "reference" if os.path.exists(r) else ("GPU" if os.path.exists(g) else "either")
            fields[name] = {"error": f"only in the {where} output" if where != "either" else "missing in both outputs"}
    rep["fields"] = fields
    worst = 0.0  # a missing file or array, or a mismatch, counts as an infinite error
    for name, f in fields.items():
        if "error" in f:
            failures.append(f"{name}: {f['error']}")
            worst = math.inf
            continue
        for comp, e in f.items():
            if "error" in e:
                failures.append(f"{name} {comp}: {e['error']}")
                worst = math.inf
            elif not e["rel_l2"] <= a.tolerance:
                failures.append(f"{name} {comp}: rel. L2 error {e['rel_l2']:.3e} above the tolerance")
            if "rel_l2" in e:
                worst = max(worst, e["rel_l2"]) if not math.isnan(e["rel_l2"]) else math.inf
    rep["worst_rel_l2"] = worst

    dtype = np.dtype("<f4" if a.precision == "sp" else "<f8")
    series = {}
    tr, tg = os.path.join(a.ref, "times.unf"), os.path.join(a.gpu, "times.unf")
    samples = {"ref": None, "gpu": None}
    if os.path.exists(tr) and os.path.exists(tg):
        s = series_errors(tr, tg, dtype, 1, samples)
        series["times.unf"] = s
        samples = {"ref": s.get("samples_ref"), "gpu": s.get("samples_gpu")}
        if "error" in s:
            failures.append(f"times.unf: {s['error']}")
        elif s["samples_ref"] != s["samples_gpu"]:
            failures.append(f"times.unf: {s['samples_ref']} vs {s['samples_gpu']} samples")
        elif not s.get("max_rel", 0.0) <= a.time_tolerance:
            failures.append(f"times.unf: rel. difference {s['max_rel']:.3e} above the time tolerance")
    else:
        failures.append("times.unf: missing in " + ("the GPU output" if os.path.exists(tr) else "the reference output"))
    for name, width in SERIES:
        r, g = os.path.join(a.ref, name), os.path.join(a.gpu, name)
        if not os.path.exists(r) and not os.path.exists(g):
            continue
        if not (os.path.exists(r) and os.path.exists(g)):
            failures.append(f"{name}: only in the {'reference' if os.path.exists(r) else 'GPU'} output")
            continue
        if samples["ref"] is None or samples["gpu"] is None:
            continue
        s = series_errors(r, g, dtype, width, samples)
        series[name] = s
        if "error" in s:
            failures.append(f"{name}: {s['error']}")
        elif a.series_tolerance is not None and not s.get("max_rel", 0.0) <= a.series_tolerance:
            failures.append(f"{name}: rel. difference {s['max_rel']:.3e} above the series tolerance")
    rep["time_series"] = series
    rep["failures"] = failures
    rep["passed"] = not failures
    return rep


def print_summary(rep):
    """The human-readable summary of a report."""
    print(f"steps: Fortran {rep['steps']['ref']}, GPU {rep['steps']['gpu']}")
    tm = rep["timing"]
    if tm.get("loop_speedup") is not None:
        print(
            f"time loop: Fortran {tm['ref_median_s']:.3f} s ({tm['ref_ms_per_step']:.2f} ms/step), "
            f"GPU {tm['gpu_median_s']:.3f} s ({tm['gpu_ms_per_step']:.3f} ms/step), "
            f"speedup {tm['loop_speedup']:.1f}x"
        )
    else:
        print(f"time loop: speedup n/a ({tm.get('note', 'no timings')})")
    for fname, errs in rep["fields"].items():
        if "error" in errs:
            print(f"  {fname:8s} {errs['error']}")
            continue
        for comp, e in errs.items():
            if "rel_l2" in e:
                print(
                    f"  {fname:8s} {comp:13s} rel.L2 {e['rel_l2']:9.2e}  max|diff| {e['max_abs']:9.2e}"
                    f"  (max|ref| {e['max_ref']:.3e})"
                )
            else:
                print(f"  {fname:8s} {comp}: {e.get('error')}")
    for name, s in rep["time_series"].items():
        if "error" in s:
            print(f"  {name}: {s['error']}")
        else:
            max_rel = s.get("max_rel", float("nan"))
            print(f"  {name}: samples {s['samples_ref']} vs {s['samples_gpu']}, max rel diff {max_rel:.2e}")
    for f in rep["failures"]:
        print(f"  FAILED: {f}")
    print(
        f"result: {'PASS' if rep['passed'] else 'FAIL'} (worst rel.L2 {rep['worst_rel_l2']:.2e}, "
        f"tolerance {rep['tolerance']:g}; frames and profiles not compared)"
    )


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="output directory of the Fortran run")
    ap.add_argument("--gpu", required=True, help="output directory of the GPU run")
    ap.add_argument("--ref-logs", nargs="+", required=True)
    ap.add_argument("--gpu-logs", nargs="+", required=True)
    ap.add_argument("--precision", choices=("sp", "dp"), default="sp")
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--time-tolerance", type=float, default=1e-3)
    ap.add_argument("--series-tolerance", type=float)
    ap.add_argument("--json")
    ap.add_argument("--meta", default="{}", help="extra JSON object stored in the report")
    a = ap.parse_args(argv)
    rep = compare(a)
    print_summary(rep)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(finite_json(rep), f, indent=2, allow_nan=False)
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
