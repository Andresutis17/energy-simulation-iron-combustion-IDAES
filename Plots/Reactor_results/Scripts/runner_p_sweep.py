"""
One lab solve at elevated pressure
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import load_module, endpoint, extract_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactor", default="reduction")
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--gas", type=float, default=None)
    ap.add_argument("--solid", type=float, default=None)
    ap.add_argument("--dp", type=float, default=None)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    module = load_module(common.LAB_SCRIPTS[args.reactor], args.reactor)
    target = dict(module.LAB)
    # Bed pressure P, gas and solid feeds x their multipliers
    target["P"] = args.p
    if args.gas is not None:
        target["gas_flow_mol"] = target["gas_flow_mol"] * args.gas
    if args.solid is not None:
        target["solid_flow_mass"] = target["solid_flow_mass"] * args.solid
    target["H"] = common.LAB_MATCH[args.reactor]["H"]
    target["n_orifice"] = common.LAB_MATCH[args.reactor]["n_orifice"]

    # The solve of this pressure point
    m, results, dp_path, _ = dp_patch.solve_lab_dp(
        module, target, dp_patch.to_m(args.dp), args.reactor,
        verbose=args.verbose)
    term = results.get("termination", "?")
    ep = endpoint(m, args.reactor)
    # The POINT row run_p_sweep reads
    point = {"reactor": args.reactor, "scale": "lab", "term": term,
             "err_mass": results.get("err_mass"),
             "gas_feasible": results.get("gas_feasible"),
             "P": args.p, "dp_mm": args.dp, "dp_path": dp_path, **ep}
    point["valid"] = (point["n_bad"] == 0
                      and (point["gas_feasible"] is None
                           or point["gas_feasible"])
                      and "optimal" in str(term))

    rows, H = extract_rows(m, args.reactor)
    common.ensure_dirs()
    with open(common.axial_csv(args.reactor, "lab", args.suffix), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = dict(point)
    meta["source"] = common.LAB_SCRIPTS[args.reactor]
    meta["particle_dia"] = dp_patch.to_m(args.dp)
    meta["gas_T"] = target["gas_T"]
    meta["solid_T"] = target["solid_T"]
    v_mf = common._safe_value(m.fs.solid_properties.voidage_mf)
    if v_mf is not None:
        meta["voidage_mf"] = v_mf
    with open(common.axial_meta(args.reactor, "lab", args.suffix), "w") as f:
        json.dump(meta, f, indent=2)
    print("POINT " + json.dumps(point), flush=True)


if __name__ == "__main__":
    main()
