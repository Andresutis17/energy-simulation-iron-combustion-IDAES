"""
Warm walk for the pressure points where the cold start doesnt work anymore
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import load_module, endpoint, extract_rows
import gather_sensitivity as gs
import lam3_common as lc
from run_p_sweep import CSV, STAGE, p_suffix

WALK = [2.0, 3.0]   # Warm steps after the cold P = 1.5 solve
MW = {"Fe2O3": 159.69, "Fe3O4": 231.53, "FeO": 71.844, "Fe": 55.845}  # g/mol


def mass_err(m):
    """
    Solid mass balance error, so what leaves the solid as oxygen must be as water in the gas 
    """
    b = m.fs.BFB
    fin = b.solid_inlet.flow_mass[0].value
    fout = b.solid_outlet.flow_mass[0].value
    n_h2o_in = (b.gas_inlet.flow_mol[0].value
                * b.gas_inlet.mole_frac_comp[0, "H2O"].value)
    gas_out = b.gas_outlet.flow_mol[0].value
    n_h2o_out = gas_out * b.gas_outlet.mole_frac_comp[0, "H2O"].value
    o_removed = 15.999e-3 * (n_h2o_out - n_h2o_in)
    return abs(fin - fout - o_removed) / fin * 100.0 if fin > 0 else None


class Walker:
    def __init__(self):
        self.module = load_module(common.LAB_SCRIPTS["reduction"],
                                  "sens_reduction")
        self.lab = self.module.LAB

    def land_cold(self, p_bar):
        """
        The first point of the sweep, solved cold
        """
        target = dict(self.lab)
        target["P"] = p_bar * 1.0e5
        target["gas_flow_mol"] = (target["gas_flow_mol"]
                                  * lc.GAS_MULT * p_bar)
        target["solid_flow_mass"] = target["solid_flow_mass"] * p_bar
        target["H"] = common.LAB_MATCH["reduction"]["H"]
        target["n_orifice"] = common.LAB_MATCH["reduction"]["n_orifice"]
        m, results, dp_path, _ = dp_patch.solve_lab_dp(
            self.module, target, dp_patch.to_m(gs.DP_MM), "reduction",
            verbose=False)
        return m, results, dp_path

    def write_point(self, m, p_bar, term, err_mass, dp_path, path):
        """
        Axial CSV, meta, and endpoint row for one solved point
        """
        ep = endpoint(m, "reduction")
        row = {"reactor": "reduction", "knob": "p_sweep", "value": p_bar,
               "P": p_bar * 1.0e5,
               "term": str(term), "err_mass": err_mass,
               "dp_mm": gs.DP_MM, "dp_path": dp_path, "path": path,
               "lambda_requested": lc.LAM3, **ep}
        row["valid"] = (row["n_bad"] == 0
                        and "optimal" in str(row.get("term"))
                        and err_mass is not None
                        and float(err_mass) <= 0.1)
        rows_z, _ = extract_rows(m, "reduction")
        common.ensure_dirs()
        with open(common.axial_csv("reduction", "lab", p_suffix(p_bar)),
                  "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_z[0].keys()))
            w.writeheader()
            w.writerows(rows_z)
        meta = dict(row)
        meta["source"] = common.LAB_SCRIPTS["reduction"]
        meta["particle_dia"] = dp_patch.to_m(gs.DP_MM)
        meta["gas_T"] = self.lab["gas_T"]
        meta["solid_T"] = self.lab["solid_T"]
        v_mf = common._safe_value(m.fs.solid_properties.voidage_mf)
        if v_mf is not None:
            meta["voidage_mf"] = v_mf
        with open(common.axial_meta("reduction", "lab", p_suffix(p_bar)),
                  "w") as f:
            json.dump(meta, f, indent=2)
        return row


def main():
    os.makedirs(gs.LOGDIR, exist_ok=True)
    with open(STAGE) as fh:
        rows = json.load(fh)

    walker = Walker()
    m, results, dp_path = walker.land_cold(1.5)
    term = results.get("termination", "?")
    row = walker.write_point(m, 1.5, term, results.get("err_mass"),
                               dp_path, "cold_dp028")
    rows = [r for r in rows if float(r["value"]) != 1.5] + [row]
    with open(STAGE, "w") as fh:
        json.dump(rows, fh, indent=1)

    solver = dp_patch._solver(walker.module)
    b = m.fs.BFB
    # The walk only moves forward from the last converged 
    p_good = 1.5
    for p_bar in WALK:
        if p_bar <= p_good:
            continue
        # The sweep, warm pressure steps, both feeds x P
        b.gas_inlet.pressure[0].set_value(p_bar * 1.0e5)
        b.gas_inlet.flow_mol[0].set_value(lc.F0_NEW * p_bar)
        b.solid_inlet.flow_mass[0].set_value(lc.BASE_SOLID * p_bar)
        # Rescale the model to the new pressure
        dp_patch.refix_rescale(m, dp_patch.to_m(gs.DP_MM))
        res = solver.solve(m.fs.BFB, tee=False)
        term = str(res.solver.termination_condition)
        err = mass_err(m)
        row = walker.write_point(m, p_bar, term, err, "warm_walk",
                                   "warm_walk")
        if row["valid"]:
            p_good = p_bar
        else:
            # One halfway rescue between the last good step and this step
            half = (p_good + p_bar) / 2.0
            b.gas_inlet.pressure[0].set_value(half * 1.0e5)
            b.gas_inlet.flow_mol[0].set_value(lc.F0_NEW * half)
            b.solid_inlet.flow_mass[0].set_value(lc.BASE_SOLID * half)
            dp_patch.refix_rescale(m, dp_patch.to_m(gs.DP_MM))
            res = solver.solve(m.fs.BFB, tee=False)
            term = str(res.solver.termination_condition)
            row = walker.write_point(m, half, term, mass_err(m),
                                       "warm_walk", "warm_walk_rescue")
            if row["valid"]:
                p_good = half
            # Put the rescue row in the stage
            rows = [r for r in rows if float(r["value"]) != half] + [row]
            with open(STAGE, "w") as fh:
                json.dump(rows, fh, indent=1)
            break
        # Put the new row in the stage
        rows = [r for r in rows if float(r["value"]) != p_bar] + [row]
        with open(STAGE, "w") as fh:
            json.dump(rows, fh, indent=1)

    lc.merge_or_force(CSV, "value", STAGE, "p_sweep_walk")


if __name__ == "__main__":
    main()
