"""
Reduction gas flow at constant lambda_H2 = 3. 
g scales the flow, y_H2 = 0.99/g keeps the H2 molar feed fixed
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

U_LAM3 = lc.UMF_PER_LAM * lc.LAM3            # u0/umf at the lambda=3 base 
G_LO = lc.BASE_Y / (1.0 - 3e-5)              # Smallest g: y_H2 reaches 1.0
G_HI = lc.UMF_HI / U_LAM3                    # Largest g: u0/umf reaches the top
GRID = [round(G_LO, 6), 1.015, 1.035, round(G_HI, 6)]    # The g values of the sweep
CSV_NAME = "sens_reduction_gasflow_lam3_operating.csv"
STAGE = os.path.join(common.DATA, "op_reduction_gasflow_lam3_points.json")


def solve_g(g):
    """
    g, scale flow and dilution, cold solve
    """
    # The sweep. gas flow x g, H2/g, lambda_H2 stays at 3
    y = round(lc.BASE_Y / g, 8)
    row = lc.cold_point("gas_scale", g, yh2=y,
                        gas_flow=lc.F0_NEW * g, lamreq=lc.LAM3)
    if not row.get("valid"):
        row = lc.cold_point("gas_scale", g, yh2=y,
                            gas_flow=lc.F0_NEW * g, lamreq=lc.LAM3, ncont=40)
    return row


def main():
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    base_row = lc.read_frozen_lam3()
    anchor = dict(base_row)
    anchor["knob"] = "gas_scale"
    anchor["value"] = 1.0

    rows = []
    # One cold solve per grid value
    for g in GRID:
        if abs(g - 1.0) > 1e-9:
            rows.append(solve_g(g))
            with open(STAGE, "w") as f:
                json.dump(rows, f, indent=1)
    rows.append(anchor)
    with open(STAGE, "w") as f:
        json.dump(rows, f, indent=1)

    lc.bootstrap_csv(CSV_NAME)
    rlo.merge(csv_name=CSV_NAME, key="value", stage=STAGE)


if __name__ == "__main__":
    main()
