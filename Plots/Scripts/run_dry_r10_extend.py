"""
Dry R10 extension, warm walk to f = 0.9 and 0.8,
without resolving the R10 points that already converged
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
import lam3_common as lc
from run_r10_tau_lam3 import CFG, write_axial_dry

gs.DP_MM = 0.28 # mm
STAGE = os.path.join(common.DATA, CFG["dry"]["stage"])


def main():
    cfg = CFG["dry"]
    mod = load_module(common.LAB_SCRIPTS["dry"], "sens_dry")
    base = dict(mod.LAB)
    base["H"] = common.LAB_MATCH["dry"]["H"]
    base["n_orifice"] = common.LAB_MATCH["dry"]["n_orifice"]
    base["particle_dia"] = dp_patch.to_m(0.28)

    # Cold solve of the base point f = 1.0, the walk starts here
    m, results, _, _ = dp_patch.solve_lab_dp(
        mod, base, base["particle_dia"], "dry", verbose=False)
    ep = endpoint(m, "dry")
    anchor = {"reactor": "dry", "knob": "tau_scale", "value": 1.0,
              "path": "cold dp anchor", "Ts_in": base["solid_T"],
              "Tg_in": base["gas_T"],
              "term": str(results.get("termination")),
              "err_mass": results.get("err_mass"),
              "gas_feasible": results.get("gas_feasible"),
              "banner_ok": mod._validity_banner(results) == "", **ep}
    anchor["valid"] = (anchor["n_bad"] == 0
                       and "optimal" in str(anchor["term"])
                       and anchor["err_mass"] is not None
                       and float(anchor["err_mass"]) <= 0.1
                       and anchor["banner_ok"])

    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB

    # The rows the R10 dry run already staged
    with open(STAGE) as fh:
        rows = json.load(fh)
    have = {float(r["value"]) for r in rows}

    # 2 extra points between the base and the first point of the R10 sweep
    for f in (0.9, 0.8):
        if f in have:
            continue
        tgt = dict(base)
        # Same tau scaling as R10. solid x f, O2 x f
        tgt["solid_flow_mass"] = lc.BASE_SOLID * f
        y = round(cfg["y_base"] * f, 8)
        rds._set_o2_feed(tgt, y)
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        rds._set_model_o2_feed(b, tgt)
        tag = f"R10 dry ext f={f:g} (y_O2={y:g})"
        term = mod._solve(b, solver, tag, False)
        if not mod._ok(term):
            mod._homotopy(m, solver, False, tag)
            term = mod._solve(b, solver, tag + " final", False)
        results = mod._collect(m, tgt, term)
        row = {"reactor": "dry", "knob": "tau_scale", "value": f,
               "path": "warm_ladder", "Ts_in": tgt["solid_T"],
               "Tg_in": tgt["gas_T"], "term": str(term),
               "err_mass": results.get("err_mass"),
               "gas_feasible": results.get("gas_feasible"),
               "banner_ok": mod._validity_banner(results) == "",
               **endpoint(m, "dry")}
        row["lambda_requested"] = cfg["lamreq"]
        row["lambda_calculated"] = row.get(cfg["lamkey"])
        row["valid"] = (row["n_bad"] == 0
                        and (row["gas_feasible"] is None
                             or row["gas_feasible"])
                        and "optimal" in str(row["term"])
                        and row["err_mass"] is not None
                        and float(row["err_mass"]) <= 0.1
                        and row["banner_ok"])
        meta = write_axial_dry(mod, m, f, term, results, tgt)
        # One retry with homotopy
        if not (row["valid"] and meta["valid"]):
            mod._homotopy(m, solver, False, tag + "retry")
            term = mod._solve(b, solver, tag + " retry", False)
            results = mod._collect(m, tgt, term)
            row.update({"term": str(term),
                        "err_mass": results.get("err_mass"),
                        "gas_feasible": results.get("gas_feasible"),
                        "banner_ok": mod._validity_banner(results) == "",
                        **endpoint(m, "dry")})
            row["valid"] = (row["n_bad"] == 0
                            and (row["gas_feasible"] is None
                                 or row["gas_feasible"])
                            and "optimal" in str(row["term"])
                            and row["err_mass"] is not None
                            and float(row["err_mass"]) <= 0.1
                            and row["banner_ok"])
            meta = write_axial_dry(mod, m, f, term, results, tgt)
        rows = [r for r in rows if float(r["value"]) != f] + [row]
        with open(STAGE, "w") as fh:
            json.dump(rows, fh, indent=1)
        if not (row["valid"] and meta["valid"]):
            break

    lc.merge_or_force(cfg["csv"], "value", STAGE, "R10dry-ext")


if __name__ == "__main__":
    main()
