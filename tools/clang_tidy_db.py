#!/usr/bin/env python3
"""Compilation database for clang-tidy, CUDA files included.

CMake's compile_commands.json compiles the .cu files with nvcc, whose options clang does not
understand. This writes BUILD/clang-tidy/compile_commands.json with the project's own files
(src/, tests/): the C++ entries as they are, the CUDA entries rewritten for clang's CUDA
front end (same defines, include paths and standard; no code is generated).

Usage: clang_tidy_db.py [BUILD]          (default: build)
       clang-tidy -p BUILD/clang-tidy src/physics/scalar_kernels.cu
"""

import json
import re
import shlex
import sys
from pathlib import Path


def cuda_entry(entry):
    """The clang command of an nvcc entry."""
    args = shlex.split(entry["command"]) if "command" in entry else list(entry["arguments"])
    nvcc = Path(args[0])
    cuda_root = nvcc.resolve().parent.parent
    directory = Path(entry["directory"])
    flags, archs = [], []
    std = "-std=c++20"

    def take(tokens):
        nonlocal std
        it = iter(tokens)
        for a in it:
            if a.startswith(("-D", "-I")) and len(a) > 2:
                flags.append(a)
            elif a in ("-D", "-I", "-isystem"):
                flags.extend([a, next(it)])
            elif a.startswith("-std="):
                std = a
            elif a == "--options-file":
                take(shlex.split((directory / next(it)).read_text()))
            elif a.startswith("--generate-code="):
                archs.extend(re.findall(r"code=\[?(?:compute_\d+,)?sm_(\d+)", a))

    take(args[1:])
    arch = archs[0] if archs else "86"
    command = [
        "clang++",
        "-x",
        "cuda",
        f"--cuda-path={cuda_root}",
        f"--cuda-gpu-arch=sm_{arch}",
        # the host side of the translation unit: the AST holds the device functions as well,
        # and a CUDA newer than clang knows does not break the device side's launch API
        "--cuda-host-only",
        "-Wno-unknown-cuda-version",
        "-nocudalib",
        std,
        *flags,
        "-c",
        entry["file"],
    ]
    return {"directory": entry["directory"], "file": entry["file"], "command": shlex.join(command)}


def main():
    build = Path(sys.argv[1] if len(sys.argv) > 1 else "build").resolve()
    repo = Path(__file__).resolve().parent.parent
    entries = json.loads((build / "compile_commands.json").read_text())
    out = []
    for e in entries:
        f = Path(e["file"]).resolve()
        if not any(f.is_relative_to(repo / d) for d in ("src", "tests")):
            continue  # dependencies built by FetchContent
        out.append(cuda_entry(e) if f.suffix == ".cu" else e)
    target = build / "clang-tidy"
    target.mkdir(exist_ok=True)
    (target / "compile_commands.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{target / 'compile_commands.json'}: {len(out)} files")


if __name__ == "__main__":
    main()
