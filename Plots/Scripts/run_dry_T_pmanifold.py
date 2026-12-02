"""
Dry reactor, pressure compensated temperature. P and T_gas move together
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
import gather_sensitivity as gs
import runner_dry_sens as rds
import lam3_common as lc

gs.DP_MM = 0.28  # mm
STAGE = os.path.join(common.DATA, "op_dry_Tp_points.json")

# The T_gas values of the sweep. Small steps low, bigger steps high
TG_RUNGS = ([675.0, 690.0, 705.0, 720.0, 735.0, 750.0, 765.0, 780.0,
             795.0, 810.0, 825.0, 840.0, 855.0, 870.0, 885.0, 900.0]
            + [925.0, 950.0, 975.0, 1000.0, 1025.0, 1050.0]
            + [1100.0, 1150.0, 1223.0])


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def main():
    rows = load_json(STAGE, [])

    from runner_axial import load_module
    mod = load_module(common.LAB_SCRIPTS["dry"], "sens_dry")
    base = dict(mod.LAB)
    base["H"] = common.LAB_MATCH["dry"]["H"]
    base["n_orifice"] = common.LAB_MATCH["dry"]["n_orifice"]
    base["particle_dia"] = dp_patch.to_m(0.28)
    m, res, _, _ = dp_patch.solve_lab_dp(
        mod, base, base["particle_dia"], "dry", verbose=False)
    ep = dp_patch.probe(m, "dry", mod, res)
    ok, _ = dp_patch.looks_ignited(ep)
    if not ok:
        sys.exit("didnt work")
    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB
    rxn = m.fs.dry_reactions
    
    def fix_to(tgt):
        """Set the model feeds to one (P, T) case"""
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        b.gas_inlet.pressure[0].fix(tgt["P"])
        rds._set_model_o2_feed(b, tgt)
        rxn._scale_factor_rxn = 1.0

    last_valid = dict(base, P=1.0e5)
    n_dead = 0
    for tgas in TG_RUNGS:
        # The sweep, T_gas increases and P moves with it, P x T_gas / 600
        P = 1.0e5 * tgas / 600.0
        landed = None
        for t_t, p_t in [(tgas, P),
                         (0.5 * (last_valid["gas_T"] + tgas),
                          1.0e5 * (0.5 * (last_valid["gas_T"] + tgas))
                          / 600.0)]:
            tgt = dict(last_valid, gas_T=t_t, P=p_t)
            fix_to(tgt)
            term = mod._solve(b, solver, f"Tg={t_t:g}", False)
            if not mod._ok(term):
                mod._homotopy(m, solver, False, f"Tg={t_t:g}")
                rxn._scale_factor_rxn = 1.0
                term = mod._solve(b, solver, f"Tg={t_t:g} final",
                                  False)
            results = mod._collect(m, tgt, term)
            ep = dp_patch.probe(m, "dry", mod, results)
            banner = mod._validity_banner(results)
            err = ep.get("err")
            row = {
                "reactor": "dry", "knob": "Tp", "value": t_t,
                "abs_flow": tgt["gas_flow_mol"],
                "path": "warm_pramp_manifold_fine",
                "P_atm": p_t, "Ts_in": tgt["solid_T"],
                "Tg_in": tgt["gas_T"], "term": str(term),
                "err_mass": err, "gas_feasible": ep.get("gas_feasible"),
                "banner_ok": banner == "",
                **ep,
            }
            # How much of the O2 that entered was used
            n_in, n_out = row.get("n_in_O2"), row.get("n_out_O2")
            if n_in:
                row["O2_utilization"] = (n_in - n_out) / n_in
            row["valid"] = (row.get("n_bad") == 0
                            and (row.get("gas_feasible") is None
                                 or row.get("gas_feasible"))
                            and "optimal" in str(row.get("term"))
                            and err is not None and float(err) <= 0.1
                            and row.get("banner_ok")
                            and (row.get("O2_utilization") or -1) > 0.01
                            and 8.0 <= (row.get("X_solid") or -1) <= 40.0)
            if row.get("valid"):
                landed = (row, tgt)
                break
        if landed:
            row, tgt = landed
            # Drop any previous row of the same T and keep this one new
            rows = [r for r in rows
                    if not (r.get("knob") == "Tp"
                            and abs(float(r.get("value", -1)) - row["value"])
                            < 1e-9)]
            rows.append(row)
            save_json(STAGE, rows)
            # The next rung starts from this point
            last_valid = tgt
            n_dead = 0
        else:
            row["value"] = tgas
            rows.append(row)    # Kept as an invalid row
            save_json(STAGE, rows)
            # Back to the last valid point before going on
            fix_to(last_valid)
            t2 = mod._solve(b, solver, f"back to Tg={last_valid['gas_T']:g}",
                            False)
            if "optimal" not in str(t2) and "acceptable" not in str(t2):
                mod._homotopy(m, solver, False, "back to base")
                rxn._scale_factor_rxn = 1.0
                mod._solve(b, solver, "back to base final", False)
            n_dead += 1
            if n_dead >= 3:
                break

    lc.bootstrap_csv("sens_dry_Tg_Pcomp_operating.csv",
                     template="sens_dry_T_gas_operating.csv")
    lc.merge_or_force("sens_dry_Tg_Pcomp_operating.csv", "value", STAGE,
                      "dryTp-manifold-fine")


if __name__ == "__main__":
    main()
