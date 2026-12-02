"""
Residence time sweep at constant stoichiometry
"""
import argparse
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import endpoint, extract_rows, load_module
import runner_dry_sens as rds
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

# dp 0.28 mm. f = tau scale factor, solid flow and reactant fraction, tau_s ~ 1/f
DP_MM = 0.28
F_GRID = [0.7425, 0.495, 0.3267]

CFG = {
    "reduction": {
        "lamkey": "lambda_H2", "lamreq": lc.LAM3, "yflag": "--yh2",
        "y_base": 0.99, "gas_mult": lc.GAS_MULT,
        "csv": "sens_reduction_tau_scale_lam3_operating.csv",
        "template": "sens_reduction_y_H2_lam3_operating.csv",
        "stage": "op_reduction_R10_points.json",
        "base_axial": "_lam3",
    },
    "wet": {
        "lamkey": "lambda_steam", "lamreq": lc.LAM_WET0, "yflag": "--yh2o",
        "y_base": 0.99, "gas_mult": None,
        "csv": "sens_wet_tau_scale_operating.csv",
        "template": "sens_wet_T_gas_operating.csv",
        "stage": "op_wet_R10_points.json",
        "base_axial": "",
    },
    "dry": {
        "lamkey": "lambda_O2", "lamreq": 1.5011135999999998, # Dry base lambda_O2
        "yflag": "--yo2",
        "y_base": 0.21, "gas_mult": None,
        "csv": "sens_dry_tau_scale_operating.csv",
        "template": "sens_dry_T_gas_operating.csv",
        "stage": "op_dry_R10_points.json",
        "base_axial": "",
    },
}


def tau_suffix(f):
    """
    Axial suffix of one f value
    """
    return f"_taufs{int(round(f * 10000)):04d}"


def fold_guard(row):
    """
    A valid row with T_solid below 900 K is a dead path, so its not valid
    """

    if row.get("valid") and rlo.num(row, "T_solid_out") < 900.0:
        row["valid"] = False
        row["solver_status"] = "off branch"
        row["validation_issues"] = "off branch Temp"
    return row


def axial_point(reactor, f, cfg):
    """
    One cold solve of an R10 point through runner_axial
    """
    # Here, the tau scaling. Solid flow and reactant fraction both multiply by f,
    # the gas flow stays constant, then tau_s goes as 1/f
    y = round(cfg["y_base"] * f, 8)
    cmd = [sys.executable, gs.RUNNER_AXIAL, "--reactor", reactor,
           "--scale", "lab", "--mode", "axial", "--solid", str(f),
           cfg["yflag"], str(y), "--dp", str(DP_MM),
           "--suffix", tau_suffix(f)]
    if cfg["gas_mult"] is not None:
        # In reduction the module base flow isnt the lambda=3 flow
        cmd += ["--gas", str(cfg["gas_mult"])]
    log = os.path.join(gs.LOGDIR, f"r10_axial_{reactor}{tau_suffix(f)}.log")
    stub = {"reactor": reactor, "knob": "tau_scale", "value": f,
            "path": "cold", "valid": False,
            "log_path": log}
    with open(log, "w") as lf:
        try:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf,
                               timeout=gs.timeout_of(reactor),
                               cwd=common.HERE, text=True, check=False)
        except subprocess.TimeoutExpired:
            stub.update(term="TIMEOUT")
            return stub
    line = next((ln for ln in p.stdout.splitlines()
                 if ln.startswith("POINT ")), None)
    if p.returncode != 0 or not line:
        stub.update(term=f"rc={p.returncode}")
        return stub
    row = json.loads(line[6:])
    err_mass = row.get("err_mass")
    row.update({
        "knob": "tau_scale", "value": f, "path": "cold",
        "lambda_requested": cfg["lamreq"],
        "lambda_calculated": row.get(cfg["lamkey"]),
        "lambda_abs_error": (abs(row[cfg["lamkey"]] - cfg["lamreq"])
                             if row.get(cfg["lamkey"]) is not None else None),
    })
    # Same valid rule as runner_sens rows
    row["valid"] = (row["n_bad"] == 0
                    and (row.get("gas_feasible") is None
                         or row["gas_feasible"])
                    and "optimal" in str(row.get("term"))
                    and err_mass is not None and float(err_mass) <= 0.1)
    if reactor == "wet":
        fold_guard(row)
    return row


def anchor_row_cold(reactor, cfg):
    """
    The f=1 family row, read from the stored base rows.
    Reduction from the lam3 row, wet from the W9 g=1 row
    """
    if reactor == "reduction":
        src = lc.read_frozen_lam3()
    else:
        with open(os.path.join(common.DATA,
                               "sens_wet_gasflow_w9_operating.csv"),
                  newline="") as fh:
            src = next(r for r in csv.DictReader(fh)
                       if r.get("value")
                       and abs(float(r["value"]) - 1.0) < 1e-9)
    row = dict(src)
    row["knob"] = "tau_scale"
    row["value"] = 1.0
    row["lambda_requested"] = cfg["lamreq"]
    return row


def run_cold(reactor, cfg):
    """The cold path for one reactor family"""
    anchor = anchor_row_cold(reactor, cfg)
    rows = [anchor]
    for f in F_GRID:
        row = axial_point(reactor, f, cfg)
        if not row.get("valid"):

            # One retry with more continuation steps
            y = round(cfg["y_base"] * f, 8)
            cmd = [sys.executable, gs.RUNNER_AXIAL, "--reactor", reactor,
                   "--scale", "lab", "--mode", "axial", "--solid", str(f),
                   cfg["yflag"], str(y), "--dp", str(DP_MM),
                   "--suffix", tau_suffix(f), "--ncont", "40"]
            if cfg["gas_mult"] is not None:
                cmd += ["--gas", str(cfg["gas_mult"])]
            log = os.path.join(
                gs.LOGDIR, f"r10_axial_{reactor}{tau_suffix(f)}_n40.log")
            with open(log, "w") as lf:
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf,
                                   timeout=gs.timeout_of(reactor) * 2,
                                   cwd=common.HERE, text=True, check=False)
            line = next((ln for ln in p.stdout.splitlines()
                         if ln.startswith("POINT ")), None)
            if p.returncode == 0 and line:
                row = json.loads(line[6:])
                err_mass = row.get("err_mass")
                row.update({
                    "knob": "tau_scale", "value": f, "path": "cold+n_cont40",
                    "lambda_requested": cfg["lamreq"],
                    "lambda_calculated": row.get(cfg["lamkey"]),
                })
                row["valid"] = (row["n_bad"] == 0
                                and (row.get("gas_feasible") is None
                                     or row["gas_feasible"])
                                and "optimal" in str(row.get("term"))
                                and err_mass is not None
                                and float(err_mass) <= 0.1)
                if reactor == "wet":
                    fold_guard(row)
        rows.append(row)
        with open(os.path.join(common.DATA, cfg["stage"]), "w") as fh:
            json.dump(rows, fh, indent=1)
        if not row.get("valid"):
            break
    return rows


def write_axial_dry(mod, m, f, term, results, tgt):
    """
    One axial CSV plus meta for a landed dry point
    """
    rows, _ = extract_rows(m, "dry")
    sfx = tau_suffix(f)
    common.ensure_dirs()
    with open(common.axial_csv("dry", "lab", suffix=sfx), "w",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ep = endpoint(m, "dry")
    err_mass = results.get("err_mass")
    banner_ok = mod._validity_banner(results) == ""
    gas_feasible = results.get("gas_feasible")
    meta = {"reactor": "dry", "scale": "lab", **ep,
            "term": str(term), "err_mass": err_mass,
            "gas_feasible": gas_feasible, "banner_ok": banner_ok,
            "tau_scale": f, "Tg_in": tgt["gas_T"], "Ts_in": tgt["solid_T"],
            "source": common.LAB_SCRIPTS["dry"]}
    meta["valid"] = (meta["n_bad"] == 0
                     and (gas_feasible is None or gas_feasible)
                     and "optimal" in str(term)
                     and err_mass is not None and float(err_mass) <= 0.1
                     and banner_ok)
    meta["particle_dia"] = dp_patch.to_m(DP_MM)
    meta["dp_path"] = "walk_from_anchor"
    v_mf = common._safe_value(m.fs.solid_properties.voidage_mf)
    if v_mf is not None:
        meta["voidage_mf"] = v_mf
    with open(common.axial_meta("dry", "lab", suffix=sfx), "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def run_dry(cfg):
    """
    The dry warm ladder route
    """
    mod = load_module(common.LAB_SCRIPTS["dry"], "sens_dry")
    base = dict(mod.LAB)
    base["H"] = common.LAB_MATCH["dry"]["H"]
    base["n_orifice"] = common.LAB_MATCH["dry"]["n_orifice"]
    base["particle_dia"] = dp_patch.to_m(DP_MM)

    m, results, _, _ = dp_patch.solve_lab_dp(
        mod, base, base["particle_dia"], "dry", verbose=False)
    ep = endpoint(m, "dry")
    validity = mod._validity_banner(results)
    err_mass = results.get("err_mass")
    anchor = {
        "reactor": "dry", "knob": "tau_scale", "value": 1.0,
        "path": "cold dp anchor", "Ts_in": base["solid_T"],
        "Tg_in": base["gas_T"], "term": str(results.get("termination")),
        "err_mass": err_mass,
        "gas_feasible": results.get("gas_feasible"),
        "banner_ok": validity == "",
        **ep,
    }
    anchor["lambda_requested"] = cfg["lamreq"]
    anchor["lambda_calculated"] = ep.get(cfg["lamkey"])
    anchor["valid"] = (anchor["n_bad"] == 0
                       and (anchor["gas_feasible"] is None
                            or anchor["gas_feasible"])
                       and "optimal" in str(anchor["term"])
                       and err_mass is not None and float(err_mass) <= 0.1
                       and anchor["banner_ok"])

    solver = mod.get_solver()
    solver.options = dict(mod.SOLVER_OPTS)
    b = m.fs.BFB

    rows = [anchor]
    for f in F_GRID:
        tgt = dict(base)
        # Same tau scaling as the cold path. Solid x f and reactant x f, gas flow constant
        tgt["solid_flow_mass"] = lc.BASE_SOLID * f
        y = round(cfg["y_base"] * f, 8)
        rds._set_o2_feed(tgt, y)
        mod.set_case(m, tgt["D"], tgt["H"], tgt["n_orifice"],
                     tgt["gas_flow_mol"], tgt["solid_flow_mass"],
                     tgt["gas_T"], tgt["solid_T"])
        rds._set_model_o2_feed(b, tgt)
        tag = f"R10 dry tau_scale f={f:g} (y_O2={y:g})"
        term = mod._solve(b, solver, tag, False)
        if not mod._ok(term):
            mod._homotopy(m, solver, False, tag)
            term = mod._solve(b, solver, tag + " final", False)
        results = mod._collect(m, tgt, term)
        row = {
            "reactor": "dry", "knob": "tau_scale", "value": f,
            "path": "warm_ladder", "Ts_in": tgt["solid_T"],
            "Tg_in": tgt["gas_T"], "term": str(term),
            "err_mass": results.get("err_mass"),
            "gas_feasible": results.get("gas_feasible"),
            "banner_ok": mod._validity_banner(results) == "",
            **endpoint(m, "dry"),
        }
        row["lambda_requested"] = cfg["lamreq"]
        row["lambda_calculated"] = row.get(cfg["lamkey"])
        row["lambda_abs_error"] = (abs(row[cfg["lamkey"]] - cfg["lamreq"])
                                   if row.get(cfg["lamkey"]) is not None
                                   else None)
        row["valid"] = (row["n_bad"] == 0
                        and (row["gas_feasible"] is None
                             or row["gas_feasible"])
                        and "optimal" in str(row["term"])
                        and row["err_mass"] is not None
                        and float(row["err_mass"]) <= 0.1
                        and row["banner_ok"])
        meta = write_axial_dry(mod, m, f, term, results, tgt)
        if not (row["valid"] and meta["valid"]):
            mod._homotopy(m, solver, False, tag + "retry")
            term = mod._solve(b, solver, tag + " retry", False)
            results = mod._collect(m, tgt, term)
            row = {
                "reactor": "dry", "knob": "tau_scale", "value": f,
                "path": "warm_ladder+homotopy", "Ts_in": tgt["solid_T"],
                "Tg_in": tgt["gas_T"], "term": str(term),
                "err_mass": results.get("err_mass"),
                "gas_feasible": results.get("gas_feasible"),
                "banner_ok": mod._validity_banner(results) == "",
                **endpoint(m, "dry"),
            }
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
        rows.append(row)
        with open(os.path.join(common.DATA, cfg["stage"]), "w") as fh:
            json.dump(rows, fh, indent=1)
        if not (row["valid"] and meta["valid"]):
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactor", required=True,
                    choices=["reduction", "wet", "dry"])
    args = ap.parse_args()
    reactor = args.reactor
    cfg = CFG[reactor]
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    if reactor == "dry":
        rows = run_dry(cfg)
    else:
        rows = run_cold(reactor, cfg)

    lc.bootstrap_csv(cfg["csv"], template=cfg["template"])
    lc.merge_or_force(cfg["csv"], "value",
                      os.path.join(common.DATA, cfg["stage"]), "R10")


if __name__ == "__main__":
    main()
