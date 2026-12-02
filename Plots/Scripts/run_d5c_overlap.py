"""
Extends the solid temperature to where it meets the gas temperature values, same bed temperature
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import endpoint, load_module
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

DP_MM = 0.28 #mm
LAM_DRY0 = 1.5011135999999998   # Dry base lambda 
TS_EXT_STEPS = [1273.0]    # Part A, feed temperatures
TG_DOWN_STEPS = [590.0, 570.0, 550.0, 530.0, 510.0]   # Part B
# Bed temperatures the solid heated sweep already covers
BAND_LO, BAND_HI = 1061.0, 1083.2
CORAL_LO = 923.0    # Low end of the CORAL temperature range
CSV_A = "sens_dry_T_solid_overlap_operating.csv"
CSV_B = "sens_dry_T_gas_overlap_operating.csv"
STAGE_A = os.path.join(common.DATA, "op_dry_D5cA_points.json")
STAGE_B = os.path.join(common.DATA, "op_dry_D5cB_points.json")


def step_row(m, tgt, results, term, label, value):
    """
    One warm ladder step, back as a row
    """
    report = endpoint(m, "dry")
    validity = mod._validity_banner(results)
    err_mass = results.get("err_mass")
    row = {
        "reactor": "dry", "knob": label, "value": value,
        "abs_flow": tgt["gas_flow_mol"],
        "path": "warm_ladder",
        "Ts_in": tgt["solid_T"], "Tg_in": tgt["gas_T"],
        "term": str(term), "err_mass": err_mass,
        "gas_feasible": results.get("gas_feasible"),
        "banner_ok": validity == "",
        **report,
    }
    row["lambda_requested"] = LAM_DRY0
    row["lambda_calculated"] = report.get("lambda_O2")
    n_in, n_out = rlo.num(row, "n_in_O2"), rlo.num(row, "n_out_O2")
    # How much of the O2 that entered was used
    if n_in:
        row["O2_utilization"] = (n_in - n_out) / n_in
    # A row counts as valid when the solve converged and the balances are correct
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

    m, results, _, _ = dp_patch.solve_lab_dp(
        mod, base, base["particle_dia"], "dry", verbose=False)
    anchor_row = step_row(m, base, results,
                          results.get("termination"), "T_solid", 1073.0)

    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB

    def walk(label, tgt, tag):
        """
        The warm walk on the solid temperature
        """
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        term = mod._solve(b, solver, tag, False)
        if not mod._ok(term):
            mod._homotopy(m, solver, False, tag)
            term = mod._solve(b, solver, tag + " final", False)
        results = mod._collect(m, tgt, term)
        return step_row(m, tgt, results, term, label,
                        tgt["solid_T"] if label == "T_solid"
                        else tgt["gas_T"])

    # Part A: The sweep, T_solid,in upward into the covered bed range
    rows_a = []
    overlap_a = False
    for ts in TS_EXT_STEPS:
        tgt = dict(base)
        tgt["solid_T"] = ts
        row = walk("T_solid", tgt, f"D5cA Ts={ts:g}")
        rows_a.append(row)
        to = rlo.num(row, "T_solid_out")
        if row["valid"] and to and to >= 1100.0:
            overlap_a = True
            break
        if not row["valid"]:
            break
        with open(STAGE_A, "w") as f:
            json.dump(rows_a, f, indent=1)
    rows_a.insert(0, anchor_row)
    with open(STAGE_A, "w") as f:
        json.dump(rows_a, f, indent=1)
    lc.bootstrap_csv(CSV_A, template="sens_dry_T_gas_operating.csv")
    lc.merge_or_force(CSV_A, "value", STAGE_A, "D5cA")

    # Part B: T_gas,in downward 
    rows_b = []
    if not overlap_a:
        # T_gas,in downward into the covered bed range
        for tg in TG_DOWN_STEPS:
            tgt = dict(base)
            tgt["gas_T"] = tg
            row = walk("T_gas", tgt, f"D5cB Tg={tg:g}")
            to = rlo.num(row, "T_solid_out")
            # Stops before the bed gets close to the low end of CORAL
            if row["valid"] and to and to < CORAL_LO + 30.0:
                if not row["valid"]:
                    rows_b.append(row)
                break
            rows_b.append(row)
            with open(STAGE_B, "w") as f:
                json.dump(rows_b, f, indent=1)
            if not row["valid"]:
                break
            # Bed below the covered range
            if to and to < BAND_LO:
                break
        with open(STAGE_B, "w") as f:
            json.dump(rows_b, f, indent=1)
        lc.bootstrap_csv(CSV_B, template="sens_dry_T_gas_operating.csv")
        lc.merge_or_force(CSV_B, "value", STAGE_B, "D5cB")


if __name__ == "__main__":
    main()
