"""
Solve the lambda_H2 = 3 baseline 
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

gs.DP_MM = 0.28 # mm


def solve_axial():
    """
    The lambda=3 axial profile
    """
    suffix = "_lam3"
    log = os.path.join(gs.LOGDIR, "axial_reduction_lab_lam3.log")
    cmd = [sys.executable, os.path.join(common.HERE, "runner_axial.py"),
           "--reactor", "reduction", "--scale", "lab", "--mode", "axial",
           "--gas", repr(lc.GAS_MULT), "--dp", str(gs.DP_MM),
           "--suffix", suffix]
    with open(log, "w") as lf:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf,
                           timeout=gs.timeout_of("reduction"),
                           cwd=common.HERE, text=True, check=False)
    line = next((ln for ln in p.stdout.splitlines()
                 if ln.startswith("POINT ")), None)
    if p.returncode != 0 or not line:
        return None
    point = json.loads(line[6:])
    return point


def main():
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    anchor = rlo.cold(rlo.BASE_LAM)

    # The baseline point, lambda_H2 = 3 at the lambda = 3 gas flow
    row = rlo.cold(lc.LAM3)
    if not row.get("valid"):
        row = rlo.cold(lc.LAM3, ncont=40)

    with open(rlo.STAGE, "w") as f:
        json.dump([row], f, indent=1)
    rlo.merge(force="--force" in sys.argv[1:])

    solve_axial()


if __name__ == "__main__":
    main()
