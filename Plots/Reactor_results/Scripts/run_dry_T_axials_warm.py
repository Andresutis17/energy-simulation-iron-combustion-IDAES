"""
Endpoint axials for the dry temperature states
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
import gather_sensitivity as gs
import runner_dry_sens as rds
from runner_axial import extract_rows, load_module
import lam3_common as lc

gs.DP_MM = 0.28 #mm
AXSTAGE = os.path.join(common.DATA, "op_dry_Tp_axials.json")

# The sweep: warm steps to two end points 
AXIALS = [
    {"tag": "dp028_tg1223", "end": 1223.0, "mode": "tgas",
     "rungs": list(range(625, 1201, 25))},   # 25 K steps
    {"tag": "dp028_g155", "end": 1.55, "mode": "gas",
     "rungs": [1.1, 1.25, 1.4]},
]


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def main():
    axst = load_json(AXSTAGE, [])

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
        sys.exit("did not work")
    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB

    def step(tgt, tag):
        """
        One warm step to the next target T
        """
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        rds._set_model_o2_feed(b, tgt)
        # Always solve from the full rate, a failed solve leaves it low
        m.fs.dry_reactions._scale_factor_rxn = 1.0
        term = mod._solve(b, solver, tag, False)
        if not mod._ok(term):
            mod._homotopy(m, solver, False, tag)
            m.fs.dry_reactions._scale_factor_rxn = 1.0
            term = mod._solve(b, solver, tag + " final", False)
        return term

    def rebase():
        """Solve the base case again"""
        step(base, "rebase")

    for spec in AXIALS:
        tag = spec["tag"]
        suffix = "_" + tag
        if os.path.exists(common.axial_meta("dry", "lab", suffix)):
            continue
        term = None
        tgt = base
        landings = []
        # Climb the rungs one warm step at a time, till the end point
        for rung in list(spec["rungs"]) + [spec["end"]]:
            if spec["mode"] == "tgas":
                tgt = dict(base, gas_T=rung)
                lbl = f"Tg={rung:g}"
            else:
                # Gas path: flow x rung, y_O2 / rung
                y_o2 = round(0.21 / rung, 8)
                tgt = dict(base, gas_flow_mol=lc.DRY_BASE_FLOW * rung)
                rds._set_o2_feed(tgt, y_o2)
                lbl = f"g={rung:g} y_O2={y_o2:g}"
            term = step(tgt, f"axial {tag} {lbl}")
            # Each rung notes how it ended
            landings.append((lbl, str(term)))
            if not mod._ok(term):
                break
        if term is None or not mod._ok(term):
            axst.append({"axial": tag, "valid": False,
                         "term": str(term), "landings": landings})
            save_json(AXSTAGE, axst)
            rebase()
            continue
        rows, H = extract_rows(m, "dry")
        common.ensure_dirs()
        with open(common.axial_csv("dry", "lab", suffix), "w",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        ep = dp_patch.probe(m, "dry", mod, mod._collect(m, tgt, term))
        meta = {
            "reactor": "dry", "scale": "lab", "term": str(term),
            "source": common.LAB_SCRIPTS["dry"],
            "particle_dia": base["particle_dia"], "dp_mm": 0.28,
            "dp_path": "warm_ladder", "gas_T": tgt["gas_T"],
            "solid_T": tgt["solid_T"], "axial_note": tag,
            **ep,
        }
        meta["valid"] = (meta.get("n_bad") == 0
                         and "optimal" in str(meta.get("term"))
                         and float(meta.get("err") or 1) <= 0.1)
        with open(common.axial_meta("dry", "lab", suffix), "w") as f:
            json.dump(meta, f, indent=2)
        axst.append(meta)
        save_json(AXSTAGE, axst)
        rebase()


if __name__ == "__main__":
    main()
