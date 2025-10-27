"""
run_all.py

Simple helper to run the three example scripts (NaiveBayes.py, SpamClassifier.py, GaussianNB.py)
and save combined stdout to `SpamClassifierOutput.txt` in the repo root.

Usage:
  python run_all.py         # runs all three and writes output file
  python run_all.py --open  # also prints the collected output after running

This intentionally runs the scripts as subprocesses to preserve their original behaviour.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "SpamClassifierOutput.txt"
SCRIPTS = ["NaiveBayes.py", "SpamClassifier.py", "GaussianNB.py"]

def run_and_save(print_after=False):
    with OUT.open('w', encoding='utf-8') as out:
        for script in SCRIPTS:
            out.write(f"--- OUTPUT FROM: {script} ---\n")
            proc = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True)
            out.write(proc.stdout)
            if proc.stderr:
                out.write("\n--- STDERR ---\n")
                out.write(proc.stderr)
            out.write("\n\n")

    if print_after:
        print(OUT.read_text(encoding='utf-8'))

if __name__ == '__main__':
    run_and_save(print_after='--open' in sys.argv)
