"""Build CENG463_Midterm_<StudentID>.zip for Teams.

    python make_submission.py 123456789

Put the compiled report at report/main.pdf first (e.g. downloaded from Overleaf).
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INCLUDE = ["src", "results", "report", "run_all.py", "make_submission.py", "requirements.txt", "README.md"]
SKIP_PARTS = {"__pycache__", ".venv", "data"}
SKIP_SUFFIX = {".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".synctex.gz", ".pyc"}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python make_submission.py <StudentID>")
    if not (ROOT / "report" / "main.pdf").exists():
        print("WARNING: report/main.pdf not found - compile the report and copy the PDF there first.")
    out = ROOT / f"CENG463_Midterm_{sys.argv[1]}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                rel = f.relative_to(ROOT)
                if SKIP_PARTS & set(rel.parts) or any(str(f).endswith(s) for s in SKIP_SUFFIX):
                    continue
                z.write(f, rel)
                n += 1
    print(f"wrote {out.name} with {n} files ({out.stat().st_size / 1e6:.1f} MB)")
