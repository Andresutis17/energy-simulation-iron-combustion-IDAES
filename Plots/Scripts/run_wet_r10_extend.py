"""
Wet R10 extension, this script adds f = 0.9 and 0.8
The sweep starts at f = 0.7425 and these two points fill the gap between f = 1.0 and that first point,
without re solving the points already staged
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import lam3_common as lc
from run_r10_tau_lam3 import CFG, axial_point, tau_suffix, fold_guard

gs.DP_MM = 0.28 #mm

STAGE = os.path.join(common.DATA, CFG["wet"]["stage"])


def main():
    # The rows the R10 wet run already set
    with open(STAGE) as fh:
        rows = json.load(fh)
    have = {float(r["value"]) for r in rows}
    # Sweep for f = 0.9 and 0.8
    for f in (0.9, 0.8):
        if f in have:
            continue
        # Cold solve through the runner
        row = axial_point("wet", f, CFG["wet"])
        if not row.get("valid"):
            # One retry but with more continuation steps
            import subprocess as sp
            y = round(CFG["wet"]["y_base"] * f, 8)
            cmd = [sys.executable, gs.RUNNER_AXIAL, "--reactor", "wet",
                   "--scale", "lab", "--mode", "axial", "--solid", str(f),
                   "--yh2o", str(y), "--dp", "0.28",
                   "--suffix", tau_suffix(f), "--ncont", "40"]
            log = os.path.join(
                gs.LOGDIR, f"r10_axial_wet{tau_suffix(f)}_n40.log")
            with open(log, "w") as lf:
                p = sp.run(cmd, stdout=sp.PIPE, stderr=lf,
                           timeout=gs.timeout_of("wet") * 2,
                           cwd=common.HERE, text=True, check=False)
            line = next((ln for ln in p.stdout.splitlines()
                         if ln.startswith("POINT ")), None)
            if p.returncode == 0 and line:
                row = json.loads(line[6:])
                row.update({"knob": "tau_scale", "value": f,
                            "path": "cold+n_cont40",
                            "lambda_requested": CFG["wet"]["lamreq"]})
                err = row.get("err_mass")
                row["valid"] = (row["n_bad"] == 0
                                and (row.get("gas_feasible") is None
                                     or row["gas_feasible"])
                                and "optimal" in str(row.get("term"))
                                and err is not None and float(err) <= 0.1)
        fold_guard(row)
        # Put the new row in the stage
        rows = [r for r in rows if float(r["value"]) != f] + [row]
        with open(STAGE, "w") as fh:
            json.dump(rows, fh, indent=1)
    # Merge into the R10 wet CSV
    lc.merge_or_force(CFG["wet"]["csv"], "value", STAGE, "R10wet-ext")


if __name__ == "__main__":
    main()
