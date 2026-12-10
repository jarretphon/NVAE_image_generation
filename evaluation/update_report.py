"""Refresh generated table rows and figures without changing authored report text."""
import csv
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
summary = ROOT / "evaluation/results/summary"
with (summary / "metrics.csv").open() as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 32 or len({(row["run"], row["temperature"]) for row in rows}) != 32:
    raise ValueError("Expected 32 unique scored settings before updating the report")
report = ROOT / "report"
p = report / "report.tex"
source = p.read_text()
tables = [match for match in re.finditer(
    r"\\begin\{longtable\}.*?\\end\{longtable\}", source, re.DOTALL
) if r"\label{tab:metrics}" in match.group()]
if len(tables) != 1:
    raise ValueError("Expected exactly one longtable labeled tab:metrics")
table = tables[0]
body = table.group()
start = body.index(r"\endhead") + len(r"\endhead")
end = body.rindex(r"\bottomrule")
if end <= start:
    raise ValueError("Metrics table has an unexpected structure")
generated = (summary / "metrics_rows.tex").read_text().strip()
updated = body[:start] + "\n" + generated + "\n" + body[end:]
# Validate inputs before replacing any report assets.
for name in ("samples_grid.png", "crop_comparison.png"):
    if not (summary / name).is_file():
        raise FileNotFoundError(summary / name)
for name in ("samples_grid.png", "crop_comparison.png"):
    shutil.copyfile(summary / name, report / "figures" / name)
shutil.copyfile(summary / "metrics_rows.tex", report / "metrics_rows.tex")
p.write_text(source[:table.start()] + updated + source[table.end():])
log = ROOT / "evaluation/results/logs/latex.log"
log.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="nvae-report-") as tmp:
    for _ in range(2):
        built = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory", tmp, "report.tex"],
            cwd=report, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        log.write_bytes(built.stdout)
        if built.returncode:
            raise RuntimeError(f"Report compilation failed. See {log}")
    shutil.copyfile(Path(tmp) / "report.pdf", report / "report.pdf")
