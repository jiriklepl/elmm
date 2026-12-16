#!/usr/bin/env python3
"""The mechanical documentation rules; the pre-commit hook runs it on the staged files.

- C++ and CUDA sources cite an ELMM quirk as `README quirk N`, and N is an entry of the
  README's list "ELMM quirks reproduced on purpose".
- Comments, messages and Markdown use the glossary's terms (GLOSSARY.md), not the plain
  tokens it lists under _Avoid_ below.

Usage: lint_docs.py [FILE...]    (no files: every tracked C++, CUDA and Markdown file)
"""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CODE = (".cpp", ".hpp", ".h", ".cu", ".cuh")
# _Avoid_ terms of GLOSSARY.md that are plain tokens, with the term to use instead
AVOID = [
    (re.compile(r"\bSTG\b"), "turbulence generator"),
    (re.compile(r"\bsubsteps?\b", re.I), "stage"),
    (re.compile(r"\bbug[- ]compatib\w*", re.I), "quirk"),
    (re.compile(r"\bresolved config\w*", re.I), "effective configuration"),
]


def quirk_numbers(readme):
    """The entry numbers of the README's list of quirks."""
    text = readme.read_text()
    section = text.split("## ELMM quirks reproduced on purpose", 1)[1].split("\n## ", 1)[0]
    return {int(n) for n in re.findall(r"^(\d+)\. ", section, flags=re.M)}


def problems(path, text, quirks):
    """The rule violations in one file, as 'path:line: message'."""
    found = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if path.suffix in CODE:
            for m in re.finditer(r"(README )?quirks? (\d+)", line):
                if not m.group(1):
                    found.append(f"{path}:{lineno}: cite as 'README quirk {m.group(2)}'")
                elif int(m.group(2)) not in quirks:
                    found.append(f"{path}:{lineno}: README has no quirk {m.group(2)}")
        for pattern, term in AVOID:
            if pattern.search(line):
                found.append(f"{path}:{lineno}: say '{term}' (GLOSSARY.md)")
    return found


def main(argv):
    if argv:
        files = [Path(a) for a in argv]
    else:
        listed = subprocess.run(["git", "ls-files"], cwd=REPO, check=True, capture_output=True, text=True).stdout
        files = [REPO / f for f in listed.split()]
    files = [f for f in files if f.suffix in (*CODE, ".md") and f.name != "GLOSSARY.md" and f.exists()]
    quirks = quirk_numbers(REPO / "README.md")
    found = [p for f in files for p in problems(f, f.read_text(), quirks)]
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
