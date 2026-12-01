import subprocess, sys

cmd = ".venv/bin/python regression_check.py 2>/dev/null"
out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
lines = [l for l in out.splitlines() if not l.startswith("district_summary:") and not l.startswith("taluka_summary:") and not l.startswith("extremes_data:") and not l.startswith("chart_series:") and not l.startswith("--- Timings ---")]
curr = "\n".join(lines).strip()

base = open("regression_baseline.txt").read().strip()
if curr == base:
    print("✓ REGRESSION CHECK PASSED EXACTLY!")
    sys.exit(0)
else:
    print("✗ REGRESSION MISMATCH!")
    import difflib
    print("\n".join(difflib.unified_diff(base.splitlines(), curr.splitlines())))
    sys.exit(1)
