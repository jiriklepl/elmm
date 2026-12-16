"""Tests of the comparison and case tools, on small synthetic files (no GPU, no Fortran).

Run: python3 -m unittest discover -s tools/tests   (ctest runs it as the test "tools")
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))

import golden  # noqa: E402
import lint_docs  # noqa: E402
import make_case  # noqa: E402

try:
    import compare_runs
    import numpy as np
except ImportError:  # the comparison needs NumPy
    np = None


def write_vtk(path, fields, coords=((0.0,), (0.0,), (0.0,))):
    """An ELMM legacy-VTK file with one point per coordinate and scalar arrays."""
    dims = [len(c) for c in coords]
    n = dims[0] * dims[1] * dims[2]
    out = b"# vtk DataFile Version 2.0\nCLMM output file\nBINARY\nDATASET RECTILINEAR_GRID\n"
    out += f"DIMENSIONS {dims[0]} {dims[1]} {dims[2]}\n".encode()
    for axis, c in zip("XYZ", coords, strict=True):
        out += f"{axis}_COORDINATES {len(c)} float\n".encode() + np.asarray(c, ">f4").tobytes() + b"\n"
    out += f"POINT_DATA {n}\n".encode()
    for name, v in fields.items():
        out += f"SCALARS {name} float\nLOOKUP_TABLE default\n".encode() + np.asarray(v, ">f4").tobytes() + b"\n"
    Path(path).write_bytes(out)


def write_series(path, values):
    np.asarray(values, "<f4").tofile(path)


@unittest.skipIf(np is None, "NumPy is not available")
class CompareRunsTest(unittest.TestCase):
    """Two one-point runs of one step that agree, and single changes that must fail."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ref, self.gpu = root / "ref", root / "gpu"
        for d in (self.ref, self.gpu):
            d.mkdir()
            for name in ("out.vtk", "U.vtk", "V.vtk", "W.vtk"):
                write_vtk(d / name, {"p": [1.5]})
            write_series(d / "times.unf", [0, 1])
            write_series(d / "tflux.unf", [0.1, float("nan"), 0.1, float("nan")])  # theta* = 0/0 in both
        self.ref_log, self.gpu_log = root / "ref.log", root / "gpu.log"
        self.ref_log.write_text(
            "tstep:            1   time:     0.000000\n Total wall clock time for time steps: 2.0\n"
        )
        self.gpu_log.write_text(" Total wall clock time for time steps: 0.5 s (1 steps, 500000.0 us/step)\n")
        self.json = root / "report.json"

    def tearDown(self):
        self.tmp.cleanup()

    def run_compare(self, ref_logs=None, gpu_logs=None, extra=()):
        argv = ["--ref", str(self.ref), "--gpu", str(self.gpu), "--json", str(self.json)]
        argv += ["--ref-logs", *map(str, ref_logs or [self.ref_log])]
        argv += ["--gpu-logs", *map(str, gpu_logs or [self.gpu_log]), *extra]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            status = compare_runs.main(argv)
        report = json.loads(self.json.read_text())
        self.assertEqual(status == 0, report["passed"])
        self.assertEqual(report["passed"], not report["failures"])
        return report, out.getvalue()

    def assert_fails(self, reason, **kw):
        report, _ = self.run_compare(**kw)
        self.assertFalse(report["passed"])
        self.assertTrue(any(reason in f for f in report["failures"]), report["failures"])
        return report

    def test_identical_runs_pass(self):
        report, text = self.run_compare()
        self.assertTrue(report["passed"], report["failures"])
        self.assertIn("speedup 4.0x", text)
        self.assertEqual(report["not_compared"], ["frames", "vertical profiles"])

    def test_field_difference_fails(self):
        write_vtk(self.gpu / "out.vtk", {"p": [2.5]})
        self.assert_fails("above the tolerance")

    def test_nan_in_one_run_fails(self):
        write_vtk(self.ref / "out.vtk", {"p": [float("nan")]})
        write_vtk(self.gpu / "out.vtk", {"p": [0.0]})
        self.assert_fails("non-finite values differ")

    def test_zero_reference_is_compared_absolutely(self):
        write_vtk(self.ref / "out.vtk", {"p": [0.0]})
        write_vtk(self.gpu / "out.vtk", {"p": [1e-3]})
        self.assertTrue(self.run_compare()[0]["passed"])
        write_vtk(self.gpu / "out.vtk", {"p": [1.0]})
        self.assert_fails("above the tolerance")

    def test_missing_times_fails(self):
        (self.gpu / "times.unf").unlink()
        self.assert_fails("times.unf: missing in the GPU output")

    def test_one_sided_series_fails(self):
        write_series(self.gpu / "Retau.unf", [1, 2, 1, 2])
        self.assert_fails("Retau.unf: only in the GPU output")

    def test_series_of_the_wrong_length_fails(self):
        write_series(self.gpu / "tflux.unf", [0.1, float("nan")])
        self.assert_fails("not one record of 2 per sample")

    def test_series_empty_in_both_pass(self):
        for d in (self.ref, self.gpu):
            write_series(d / "mflux.unf", [])  # created by store%tstar without moisture
        self.assertTrue(self.run_compare()[0]["passed"])

    def test_shifted_coordinates_fail(self):
        write_vtk(self.gpu / "out.vtk", {"p": [1.5]}, coords=((1.0,), (0.0,), (0.0,)))
        self.assert_fails("x coordinates differ")

    def test_different_arrays_fail(self):
        write_vtk(self.gpu / "out.vtk", {"p": [1.5], "u": [0.0]})
        self.assert_fails("arrays differ")

    def test_missing_required_file_fails(self):
        (self.gpu / "W.vtk").unlink()
        self.assert_fails("W.vtk: only in the reference output")

    def test_time_difference_fails(self):
        write_series(self.gpu / "times.unf", [0, 100])
        self.assert_fails("above the time tolerance")

    def test_series_values_are_informational_unless_a_tolerance_is_given(self):
        write_series(self.gpu / "tflux.unf", [0.1, float("nan"), 0.2, float("nan")])
        self.assertTrue(self.run_compare()[0]["passed"])
        self.assert_fails("above the series tolerance", extra=("--series-tolerance", "0.1"))

    def test_divergence_in_a_log_fails(self):
        self.ref_log.write_text(self.ref_log.read_text() + " Solution diverged. 1\n")  # ELMM exits with 0
        report = self.assert_fails("the solution diverged")
        self.assertIsNone(report["timing"]["loop_speedup"])

    def test_fortran_stop_fails(self):
        self.ref_log.write_text(self.ref_log.read_text() + "STOP Pressure gradient profile empty.\n")
        self.assert_fails("stopped (Fortran STOP)")

    def test_log_without_summary_fails(self):
        self.ref_log.write_text("tstep:            1   time:     0.000000\n")
        self.assert_fails("no time-loop summary")

    def test_unequal_repetitions_have_no_speedup(self):
        second = Path(self.tmp.name) / "gpu2.log"
        second.write_text(" Total wall clock time for time steps: 0.5 s (2 steps, 250000.0 us/step)\n")
        report = self.assert_fails("step counts differ", gpu_logs=[self.gpu_log, second])
        self.assertIsNone(report["timing"]["loop_speedup"])
        self.assertIn("different numbers of steps", report["timing"]["note"])

    def test_zero_gpu_time_is_reported(self):
        self.gpu_log.write_text(" Total wall clock time for time steps: 0.0 s (1 steps, 0.0 us/step)\n")
        report, text = self.run_compare()
        self.assertIsNone(report["timing"]["loop_speedup"])
        self.assertIn("speedup n/a", text)


TIME_STEPPING = """time_stepping(
  CFL = 0.5,
  max_number_of_time_steps=10, end_time=50,
  U_max = [30, 0, 0], ! the largest velocity
  U_min = [1, 0, 0],
)
"""


class MakeCaseTest(unittest.TestCase):
    """Overrides change exactly one value; a used destination is refused."""

    def test_override_keeps_the_neighbours(self):
        out = make_case.set_field(TIME_STEPPING, "time_stepping", "max_number_of_time_steps", 3)
        self.assertEqual(out, TIME_STEPPING.replace("max_number_of_time_steps=10", "max_number_of_time_steps=3"))
        out = make_case.set_field(TIME_STEPPING, "time_stepping", "end_time", 7.5)
        self.assertEqual(out, TIME_STEPPING.replace("end_time=50", "end_time=7.5"))

    def test_single_line_object_without_newline(self):
        text = "time_stepping(U_max=[30,0,0],dt_min=0.03,dt_max=0.05,end_time=10,max_number_of_time_steps=3)"
        out = make_case.set_field(text, "time_stepping", "max_number_of_time_steps", 4)
        self.assertEqual(out, text.replace("time_steps=3)", "time_steps=4)"))

    def test_commented_assignment_is_left_and_the_field_added(self):
        text = "time_stepping(\n  CFL = 0.5, ! end_time = 9\n!  max_number_of_time_steps = 3000,\n)"
        out = make_case.set_field(text, "time_stepping", "max_number_of_time_steps", 3)
        self.assertEqual(out, text.replace("time_stepping(", "time_stepping(max_number_of_time_steps = 3, ", 1))
        out = make_case.set_field(text, "time_stepping", "end_time", 2)
        self.assertTrue(out.startswith("time_stepping(end_time = 2, \n  CFL = 0.5, ! end_time = 9"), out)

    def test_similar_names_are_not_touched(self):
        text = "time_stepping(xend_time = 1, end_time = 2)"
        self.assertEqual(
            make_case.set_field(text, "time_stepping", "end_time", 3), "time_stepping(xend_time = 1, end_time = 3)"
        )

    def test_a_used_destination_is_refused(self):
        cases = TOOLS.parent / "cases"
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "case"
            make_case.main([str(cases / "cbl"), str(dst)])
            with self.assertRaises(SystemExit) as e:
                make_case.main([str(cases / "channel"), str(dst)])
            self.assertIn("not an empty directory", str(e.exception))
            # an empty directory is fine, and receives exactly the case's files
            fresh = Path(tmp) / "fresh"
            fresh.mkdir()
            make_case.main([str(cases / "channel"), str(fresh), "--steps", "3"])
            self.assertEqual(sorted(os.listdir(fresh)), sorted(p.name for p in (cases / "channel").glob("*.conf")))


class GoldenTest(unittest.TestCase):
    def test_differences(self):
        a = {"x": {"exit": 0, "nodes": [46, 46], "files": {"out.vtk": "1", "U.vtk": "2"}}}
        self.assertEqual(golden.differences(a, a), [])
        b = {"x": {"exit": 2, "nodes": [47, 47], "files": {"out.vtk": "9", "V.vtk": "3"}}, "y": a["x"]}
        self.assertEqual(
            golden.differences(a, b),
            [
                "x: exit status 0 vs 2",
                "x: graph nodes [46, 46] vs [47, 47]",
                "x: U.vtk only in A",
                "x: V.vtk only in B",
                "x: out.vtk differs",
                "y: only in B",
            ],
        )


class LintDocsTest(unittest.TestCase):
    def test_quirk_citations_and_glossary_terms(self):
        quirks = {1, 3}
        code = "// README quirk 3\n// ELMM quirk 1 (README)\n// README quirk 9\n// the STG plane\n"
        self.assertEqual(
            lint_docs.problems(Path("a.cpp"), code, quirks),
            [
                "a.cpp:2: cite as 'README quirk 1'",
                "a.cpp:3: README has no quirk 9",
                "a.cpp:4: say 'turbulence generator' (GLOSSARY.md)",
            ],
        )
        # Markdown: glossary terms only; identifiers are not words
        self.assertEqual(
            lint_docs.problems(Path("a.md"), "quirk 9 of StgConfig, a substep", quirks),
            ["a.md:1: say 'stage' (GLOSSARY.md)"],
        )


if __name__ == "__main__":
    unittest.main()
