"""Build all 52 chapter and worked-solution notebooks deterministically from percent-format sources.

Usage:
    python tools/build_notebooks.py [--check] [--only 01 02 ...]

Sources:
    lessons/01_*.py .. lessons/26_*.py                   -> notebooks/part*/*.ipynb
    solution_lessons/01_solutions.py .. 26_solutions.py  -> solutions/01_solutions.ipynb .. solutions/26_solutions.ipynb
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def part_dir(chapter_num: int) -> str:
    if 1 <= chapter_num <= 4:
        return "part1_measurement"
    if 5 <= chapter_num <= 10:
        return "part2_probability_statistics"
    if 11 <= chapter_num <= 16:
        return "part3_data_analysis"
    if 17 <= chapter_num <= 19:
        return "part4_advanced"
    if 20 <= chapter_num <= 26:
        return "part5_examples"
    raise ValueError(f"Unknown chapter number: {chapter_num}")


def parse_source(path: Path) -> list:
    cells = []
    kind, lines = None, []

    def flush():
        if kind is None:
            return
        source = "\n".join(lines).strip()
        if not source:
            return
        if kind == "markdown":
            cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            ast.parse(source, filename=str(path))
            cells.append(nbformat.v4.new_code_cell(source))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        elif kind == "markdown":
            if line.startswith("# "):
                lines.append(line[2:])
            elif line == "#":
                lines.append("")
            elif not line.strip():
                lines.append("")
            else:
                raise ValueError(f"Uncommented Markdown in {path}: {line}")
        elif kind == "code":
            lines.append(line)
        elif line.strip():
            raise ValueError(f"Source must begin with a cell marker: {path}")
    flush()
    return cells


def expected_notebook(path: Path, rel_source: str):
    cells = parse_source(path)
    preamble = (ROOT / "lessons" / "_preamble.py").read_text(encoding="utf-8").strip()
    first_code = next((i for i, c in enumerate(cells) if c.cell_type == "code"), min(1, len(cells)))
    cells.insert(first_code, nbformat.v4.new_code_cell(preamble))
    for index, cell in enumerate(cells):
        cell.id = f"{path.stem[:40]}-{index:02d}"
    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "errprop": {
                "source": rel_source,
                "version": "1.0.0",
                "data_status": (
                    "Exact analytical closed forms, GUM/NIST reference benchmarks, Monte Carlo coverage checks, "
                    "and bundled NVE Lennard-Jones molecular-dynamics time series"
                ),
            },
        },
    )


def sync_pair(source: Path, target: Path, rel_source: str, check_only: bool) -> None:
    expected = expected_notebook(source, rel_source)
    if check_only:
        if not target.is_file():
            raise SystemExit(f"Missing target notebook: {target.relative_to(ROOT)}")
        actual = nbformat.read(target, as_version=4)
        for notebook in (expected, actual):
            nbformat.validate(notebook)
        sig = lambda n: [(c.cell_type, c.source) for c in n.cells]
        if sig(actual) != sig(expected):
            raise SystemExit(f"Notebook is out of sync: {target.relative_to(ROOT)}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            actual = nbformat.read(target, as_version=4)
            old_code = [c for c in actual.cells if c.cell_type == "code"]
            new_code = [c for c in expected.cells if c.cell_type == "code"]
            if [c.source for c in old_code] == [c.source for c in new_code]:
                for old, new in zip(old_code, new_code, strict=True):
                    new.outputs = old.get("outputs", [])
                    new.execution_count = old.get("execution_count")
                if "execution_engine" in actual.metadata.get("errprop", {}):
                    expected.metadata.errprop.execution_engine = actual.metadata.errprop.execution_engine
                if "language_info" in actual.metadata:
                    expected.metadata.language_info = actual.metadata.language_info
        nbformat.write(expected, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional two-digit prefixes, e.g. 01 02")
    args = parser.parse_args()

    lesson_sources = sorted((ROOT / "lessons").glob("[0-9][0-9]_*.py"))
    solution_dir = ROOT / "solution_lessons"
    solution_sources = sorted(solution_dir.glob("[0-9][0-9]_*.py")) if solution_dir.is_dir() else []

    if not args.only:
        if len(lesson_sources) != 26:
            raise SystemExit(f"Expected 26 lesson sources in lessons/, found {len(lesson_sources)}")
        if len(solution_sources) != 26:
            raise SystemExit(f"Expected 26 solution sources in solution_lessons/, found {len(solution_sources)}")

    prefixes = tuple(args.only) if args.only else None
    count = 0
    for source in lesson_sources:
        if prefixes and not source.stem.startswith(prefixes):
            continue
        ch_num = int(source.stem[:2])
        target = ROOT / "notebooks" / part_dir(ch_num) / f"{source.stem}.ipynb"
        sync_pair(source, target, f"lessons/{source.name}", args.check)
        count += 1

    for source in solution_sources:
        if prefixes and not source.stem.startswith(prefixes):
            continue
        out_name = f"{source.stem[:2]}_solutions.ipynb"
        target = ROOT / "solutions" / out_name
        sync_pair(source, target, f"solution_lessons/{source.name}", args.check)
        count += 1

    print(f"{'Checked' if args.check else 'Built'} {count} synchronized notebooks.")


if __name__ == "__main__":
    main()
