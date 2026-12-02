"""
Dry gas flow at constant lambda_O2 = 1.501
Warm ladder in one process, g scales the flow and y_O2 = 0.21/g
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import endpoint, load_module
import runner_dry_sens as rds
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

DP_MM = 0.28                     # mm
UMF_HI_EXT = 60.0                # How far the sweep goes, u0/umf = 60
G_MAX = round(UMF_HI_EXT / lc.UMF_DRY0, 6)     # The g that reaches that 60
STEPS = [1.1, 1.25, 1.4, 1.55, G_MAX]          # the g values of the sweep
Y_O2_BASE = 0.21                 # O2 fraction of the base case
LAM_DRY0 = 1.5011135999999998   # Dry lambda baseline
CSV_NAME = "sens_dry_gasflow_d9_operating.csv"    
STAGE = os.path.join(common.DATA, "op_dry_D9_points.json")  


def step_row(m, tgt, results, term, g):
    """
    One solved point as a row
    """
    report = endpoint(m, "dry")
    validity = mod._validity_banner(results)
    err_mass = results.get("err_mass")
    row = {
        "reactor": "dry", "knob": "gas_scale", "value": g,
        "abs_flow": tgt["gas_flow_mol"],
        "path": "warm_ladder",
        "Ts_in": tgt["solid_T"], "Tg_in": tgt["gas_T"],
        "term": str(term), "err_mass": err_mass,
        "gas_feasible": results.get("gas_feasible"),
        "banner_ok": validity == "",
        **report,
    }
    calc = report.get("lambda_O2")
    row["lambda_requested"] = LAM_DRY0
    row["lambda_calculated"] = calc
    # How much of the O2 that entered was used
    n_in, n_out = rlo.num(row, "n_in_O2"), rlo.num(row, "n_out_O2")
    if n_in:
        row["O2_utilization"] = (n_in - n_out) / n_in
    row["valid"] = (row["n_bad"] == 0
                    and (row["gas_feasible"] is None or row["gas_feasible"])
                    and "optimal" in str(row["term"])
                    and err_mass is not None and float(err_mass) <= 0.1
                    and row["banner_ok"])
    return row


def main():
    global mod
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    mod = load_module(common.LAB_SCRIPTS["dry"], "sens_dry")
    base = dict(mod.LAB)
    base["H"] = common.LAB_MATCH["dry"]["H"]
    base["n_orifice"] = common.LAB_MATCH["dry"]["n_orifice"]
    base["particle_dia"] = dp_patch.to_m(DP_MM)

    # Cold solve of the base point g = 1.0, the ladder starts here
    m, results, _, _ = dp_patch.solve_lab_dp(
        mod, base, base["particle_dia"], "dry", verbose=False)
    anchor_row = step_row(m, base, results, results.get("termination"), 1.0)
    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB

    rows = []
    for g in STEPS:
        tgt = dict(base)
        # The sweep. gas flow x g and y_O2 / g, lambda_O2 stays constant at 1.501
        tgt["gas_flow_mol"] = lc.DRY_BASE_FLOW * g
        y_o2 = round(Y_O2_BASE / g, 8)
        rds._set_o2_feed(tgt, y_o2)
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        rds._set_model_o2_feed(b, tgt)
        term = mod._solve(b, solver, f"g={g:g}", False)
        if not mod._ok(term):
            mod._homotopy(m, solver, False, f"g={g:g}")
            term = mod._solve(b, solver, f"g={g:g} final", False)
        results = mod._collect(m, tgt, term)
        row = step_row(m, tgt, results, term, g)
        rows.append(row)
        with open(STAGE, "w") as f:
            json.dump(rows, f, indent=1)
        if not row["valid"]:
            break

    rows.insert(0, anchor_row)
    with open(STAGE, "w") as f:
        json.dump(rows, f, indent=1)
    lc.bootstrap_csv(CSV_NAME, template="sens_dry_T_gas_operating.csv")
    lc.merge_or_force(CSV_NAME, "value", STAGE, "D9")


if __name__ == "__main__":
    main()
