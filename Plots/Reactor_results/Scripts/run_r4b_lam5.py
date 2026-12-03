"""
Reduction stoichiometry moved up to lambda_H2 = 5, at the lambda = 3 gas flow
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import lam3_common as lc

gs = lc.gs

Y_GRID = [0.99, 0.891, 0.792, 0.6925, 0.594]  # y_H2 values
LAM_OF_Y = 5.0505                      # lambda = 5.0505 * y at this flow
FLOW = lc.F0_NEW * 5.0 / 3.0           # lambda = 5 gas flow
U_REF = 63.0                           # u0/umf this flow gives
STAGE = os.path.join(common.DATA, "op_reduction_r4blam5_points.json")


def main():
    rows = []
    # Points already staged, arent re solved
    if os.path.exists(STAGE):
        rows = json.load(open(STAGE))
    have = {round(float(r["yh2"]), 6) for r in rows}
    for y in Y_GRID:
        if round(y, 6) in have:
            continue
        # y_H2 decreases, lambda_H2 = 5.0505 * y at this flow
        lam = LAM_OF_Y * y
        label = f"lam5_y{int(round(y * 10000)):04d}"
        r = lc.cold_point(label=label, value=lam, yh2=y, gas_flow=FLOW,
                          solid_flow=lc.BASE_SOLID, lamreq=lam)
                          
        # Checks if lambda lands on the requested value and u0/umf on the reference
        ok_lam = (r.get("lambda_H2") is not None
                  and abs(float(r["lambda_H2"]) / lam - 1) < 1e-4)
        ok_u = (r.get("u_g_over_umf") is not None
                and abs(float(r["u_g_over_umf"]) / U_REF - 1) < 5e-3)
        r["yh2"] = y
        r["u_ref"] = U_REF
        r["gate_lam"] = ok_lam
        r["gate_u"] = ok_u
        rows.append(r)
        with open(STAGE, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
