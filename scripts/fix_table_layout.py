"""Layout-only post-processing of generated LaTeX tables for the report (no numbers are changed).

Usage (from the repository root, after the experiment scripts and before compiling the report):
    python scripts/fix_table_layout.py

Idempotent. It
  1. escapes unescaped %, & and # in \\caption lines of every table in outputs/tables/*.tex;
  2. converts the short longtables that are wider than the text block into a floating table scaled down
     to the text width (they fit on one page);
  3. replaces \\resizebox{\\linewidth}{!} by \\adjustbox{max width=\\linewidth}, which shrinks wide tables
     exactly as before but no longer enlarges narrow ones (an enlarged 3-column table was taller than a page);
  4. widens the paragraph columns of q1c_pipeline_variants and q2d_imbalance_classwise_validation so
     that long class/parameter names do not overflow their cells (the tables are scaled to the text
     width anyway).
The .csv files are not touched.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TABLES_DIR  # noqa: E402

LONGTABLE_TO_RESIZED = ["q2e_subgroup_errors", "q3e_residuals_by_group", "q4b_leaf_rules"]
COLUMN_FORMATS = {
    "q1c_pipeline_variants": ("lp{0.16\\linewidth}p{0.17\\linewidth}p{0.2\\linewidth}rlrr",
                              "lp{0.16\\linewidth}p{0.22\\linewidth}p{0.3\\linewidth}rlrr"),
    "q2d_imbalance_classwise_validation": ("lp{0.16\\linewidth}rrrrrrrrrrrrr", "lp{0.19\\linewidth}rrrrrrrrrrrrr"),
}


def escape_captions(text: str) -> str:
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if ln.startswith("\\caption{"):
            lines[i] = re.sub(r"(?<!\\)([%&#])", r"\\\1", ln)
    return "\n".join(lines)


def longtable_to_resized(text: str) -> str:
    if "\\begin{longtable}" not in text:
        return text                                   # already converted
    m = re.search(r"\\begin\{longtable\}\{(?P<spec>.*?)\}\n(?P<cap>\\caption\{.*?\}\\label\{.*?\})\\\\\n"
                  r"(?P<head>\\toprule\n.*?\\midrule\n)\\endfirsthead\n.*?\\endhead\n"
                  r"(?P<body>.*?)\\end\{longtable\}", text, flags=re.S)
    assert m, "unexpected longtable layout"
    return ("\\begin{table}[htbp]\n\\centering\n\\small\n" + m["cap"] + "\n"
            "\\adjustbox{max width=\\linewidth}{%\n\\begin{tabular}{" + m["spec"] + "}\n"
            + m["head"] + m["body"] + "\\end{tabular}}\n\\end{table}\n")


def main() -> None:
    changed = []
    for path in sorted(TABLES_DIR.glob("*.tex")):
        text = path.read_text(encoding="utf-8")
        new = escape_captions(text)
        if path.stem in LONGTABLE_TO_RESIZED:
            new = longtable_to_resized(new)
        new = new.replace("\\resizebox{\\linewidth}{!}{%", "\\adjustbox{max width=\\linewidth}{%")
        if path.stem in COLUMN_FORMATS:
            old_fmt, new_fmt = COLUMN_FORMATS[path.stem]
            new = new.replace("\\begin{tabular}{" + old_fmt + "}", "\\begin{tabular}{" + new_fmt + "}")
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(path.name)
    print("layout fixed:", ", ".join(changed) if changed else "nothing to change")


if __name__ == "__main__":
    main()
