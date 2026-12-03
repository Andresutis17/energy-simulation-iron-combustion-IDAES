"""
One explicit lambda_H2 = 3 point because runner_sens cant express the two knob combination
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import dp_patch
from runner_axial import endpoint, load_module
from runner_sens import _set_reactant_fraction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reactor", default="reduction")
    ap.add_argument("--label", required=True)
    ap.add_argument("--value", required=True, type=float)
    ap.add_argument("--yh2", type=float, default=None)
    ap.add_argument("--ywater", type=float, default=None)
    ap.add_argument("--lamkey", default="lambda_H2",
                    choices=["lambda_H2", "lambda_steam", "lambda_O2"])
    ap.add_argument("--gas-flow", type=float, required=True)
    ap.add_argument("--solid-flow", type=float, default=None)
    ap.add_argument("--tgas", type=float, default=None)
    ap.add_argument("--tsolid", type=float, default=None)
    ap.add_argument("--lamreq", type=float, default=None)
    ap.add_argument("--ncont", type=int, default=None)
    ap.add_argument("--dp", type=float, default=None)
    args = ap.parse_args()

    # The lab base case
    mod = load_module(common.LAB_SCRIPTS[args.reactor], f"sens_{args.reactor}")
    target = dict(mod.LAB)
    target["H"] = common.LAB_MATCH[args.reactor]["H"]
    target["n_orifice"] = common.LAB_MATCH[args.reactor]["n_orifice"]
    if args.yh2 is not None:
        # Same composition math as the y_H2 sweep 
        _set_reactant_fraction(target, "H2", args.yh2)
    if args.ywater is not None:
        # Same composition math as the y_H2O sweep  
        _set_reactant_fraction(target, "H2O", args.ywater)
    target["gas_flow_mol"] = args.gas_flow
    if args.solid_flow is not None:
        target["solid_flow_mass"] = args.solid_flow
    if args.tgas is not None:
        target["gas_T"] = args.tgas
    if args.tsolid is not None:
        target["solid_T"] = args.tsolid

    # One solve at the requested family point
    if args.dp is not None:
        m, results, dp_path, _ = dp_patch.solve_lab_dp(
            mod, target, dp_patch.to_m(args.dp), args.reactor,
            verbose=False, ncont=args.ncont)
    else:
        dp_path = None
        solve_opts = {"n_cont": args.ncont} if args.ncont else {}
        # One solve per process
        m, results = mod.solve_case(target, verbose=False, **solve_opts)

    report = endpoint(m, args.reactor)
    validity = getattr(mod, "_validity_banner", lambda res: "")(results)
    err_mass = results.get("err_mass")
    # The POINT row lam3_common reads
    point = {
        "reactor": args.reactor, "knob": args.label, "value": args.value,
        "abs_flow": target.get("gas_flow_mol"),
        "path": ("cold+n_cont40" if args.ncont else "cold")
                if dp_path is None else
                dp_path + ("+n_cont40" if args.ncont else ""),
        "Ts_in": target["solid_T"], "Tg_in": target["gas_T"],
        "term": results.get("termination", "?"), "err_mass": err_mass,
        "gas_feasible": results.get("gas_feasible"), "banner_ok": validity == "",
        **report,
    }
    if args.lamreq is not None:
        calc = report.get(args.lamkey)
        point["lambda_requested"] = args.lamreq
        point["lambda_calculated"] = calc
        point["lambda_abs_error"] = abs(calc - args.lamreq) \
            if calc is not None else None
    point["valid"] = (point["n_bad"] == 0
                      and (point["gas_feasible"] is None or point["gas_feasible"])
                      and "optimal" in str(point["term"])
                      and err_mass is not None and float(err_mass) <= 0.1
                      and point["banner_ok"])
    print("POINT " + json.dumps(point), flush=True)


if __name__ == "__main__":
    main()
