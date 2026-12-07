"""Reproduce every table and figure.

    python run_all.py               # Q1-Q5(a-d); does NOT touch the classification test set
    python run_all.py --final-test  # additionally runs the one-time test evaluation (Q5e)

Q3 includes its own final regression test evaluation after its configurations are frozen.
"""
import argparse
import subprocess
import sys
import time

STEPS = ["src.env_info", "src.q1_data_leakage", "src.q2_classification", "src.q3_regression",
         "src.q4_trees_ensembles", "src.q5_selection"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="pass --force to the final test step")
    a = ap.parse_args()
    steps = [[s] for s in STEPS]
    if a.final_test:
        steps.append(["src.q5_final_test"] + (["--force"] if a.force else []))
    for s in steps:
        t0 = time.time()
        print(f"\n>>> python -m {' '.join(s)}", flush=True)
        subprocess.run([sys.executable, "-m", *s], check=True)
        print(f"<<< {s[0]} finished in {time.time() - t0:.0f}s", flush=True)
