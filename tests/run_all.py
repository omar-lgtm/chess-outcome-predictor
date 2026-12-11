"""
Run every test script, one after another, and print a one-line result for each.

Run it from the project folder with:  python -m tests.run_all
Exits with an error if any script fails, so CI can use it.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    scripts = sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    failed = []
    for name in scripts:
        start = time.perf_counter()
        run = subprocess.run([sys.executable, "-m", f"tests.{name}"], cwd=ROOT,
                             capture_output=True, text=True)
        seconds = time.perf_counter() - start
        if run.returncode == 0:
            print(f"PASS  {name}  ({seconds:.0f} s)", flush=True)
        else:
            failed.append(name)
            print(f"FAIL  {name}  ({seconds:.0f} s)\n{run.stdout[-3000:]}{run.stderr[-3000:]}", flush=True)
    print(f"\n{len(scripts) - len(failed)} of {len(scripts)} test scripts passed.")
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
