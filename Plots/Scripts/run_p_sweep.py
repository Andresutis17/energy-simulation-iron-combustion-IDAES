"""Reduction pressure sweep: 1.5, 2 and 3 bar with both feeds
scaled by P"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import lam3_common as lc

gs.DP_MM = 0.28

P_GRID = [1.5, 2.0, 3.0]
Y_H2 = 0.99
CSV = "sens_reduction_p_sweep_operating.csv"
TEMPLATE = "sens_reduction_y_H2_lam3_operating.csv"
STAGE = os.path.join(common.DATA, "op_reduction_p_sweep_points.json")
RUNNER = os.path.join(common.HERE, "runner_p_sweep.py")

MW = {"Fe2O3": 159.69, "Fe3O4": 231.53, "FeO": 71.844, "Fe": 55.845}
NFE_IN = 2.0 / MW["Fe2O3"] * 1000.0   # mol Fe per kg of fresh OC


def p_suffix(p):
    return f"_P{int(round(p * 100)):03d}"


def p_point(p_bar, ncont=None):
    """One cold axial solve at pressure p_bar through runner_p_sweep"""
    cmd = [sys.executable, RUNNER,
           "--reactor", "reduction",
           "--p", str(p_bar * 1.0e5),
           "--gas", str(lc.GAS_MULT * p_bar),
           "--solid", str(p_bar),
           "--dp", str(gs.DP_MM),
           "--suffix", p_suffix(p_bar)]
    if ncont:
        cmd += ["--ncont", str(ncont)]
    log = os.path.join(gs.LOGDIR, f"p_sweep_axial_P{int(p_bar * 100):03d}"
                                  f"{'_n40' if ncont else ''}.log")
    with open(log, "w") as lf:
        try:
            prc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf,
                                 timeout=gs.timeout_of("reduction") * 2,
                                 cwd=common.HERE, text=True, check=False)
        except subprocess.TimeoutExpired:
            return {"reactor": "reduction", "knob": "p_sweep",
                    "value": p_bar, "P": p_bar * 1.0e5,
                    "term": "TIMEOUT", "valid": False, "log_path": log}
    line = next((ln for ln in prc.stdout.splitlines()
                 if ln.startswith("POINT ")), None)
    if prc.returncode != 0 or not line:
        return {"reactor": "reduction", "knob": "p_sweep",
                "value": p_bar, "P": p_bar * 1.0e5,
                "term": f"rc={prc.returncode}", "valid": False,
                "log_path": log}
    row = json.loads(line[6:])
    row.update({"knob": "p_sweep", "value": p_bar, "P": p_bar * 1.0e5,
                "lambda_requested": lc.LAM3, "log_path": log})
    err = row.get("err_mass")
    row["valid"] = (row["n_bad"] == 0
                    and (row.get("gas_feasible") is None
                         or row["gas_feasible"])
                    and "optimal" in str(row.get("term"))
                    and err is not None and float(err) <= 0.1)
    return row


def extents(w_out):
    """Per-pass step extents [mol/kg feed] from the outlet solid
    composition, Fe-anchored"""
    n_loc = {k: w_out[k] / MW[k] * 1000.0 for k in MW}
    nfe = (2.0 * n_loc["Fe2O3"] + 3.0 * n_loc["Fe3O4"]
           + n_loc["FeO"] + n_loc["Fe"])
    mfac = NFE_IN / nfe
    n = {k: n_loc[k] * mfac for k in MW}
    e1 = (NFE_IN / 2.0 - n["Fe2O3"]) / 3.0
    e2 = 2.0 * e1 - n["Fe3O4"]
    e3 = 3.0 * e2 - n["FeO"]
    return e1, e2, e3


def main():
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    anchor_src = lc.read_frozen_lam3()
    anchor = dict(anchor_src)
    anchor.update({"knob": "p_sweep", "value": 1.0, "P": 1.0e5,
                   "lambda_requested": lc.LAM3})

    rows = [anchor]
    # The sweep: P = 1.5, 2 and 3 bar, both feeds scaled by P
    for p_bar in P_GRID:
        row = p_point(p_bar)
        if not row.get("valid"):
            row = p_point(p_bar, ncont=40)
        rows.append(row)
        with open(STAGE, "w") as fh:
            json.dump(rows, fh, indent=1)

    lc.bootstrap_csv(CSV, template=TEMPLATE)
    lc.merge_or_force(CSV, "value", STAGE, "p_sweep")


if __name__ == "__main__":
    main()
