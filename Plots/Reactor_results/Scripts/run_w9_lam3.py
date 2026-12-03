"""
Wet reacto, gas flow at constant lambda_steam = 1.244. g scales the flow,
y_H2O = 0.99/g keeps the steam molar feed fixed
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

UMF_HI_EXT = 60.0                # How far the sweep goes u0/umf = 60
G_MAX = round(UMF_HI_EXT / lc.UMF_WET0, 6)    # The g that reaches 60
G_FLOOR = round(lc.BASE_Y / (1 - 3e-5), 6)     # The g at pure steam, y_H2O = 1.0
GRID = [G_FLOOR, 1.3, 1.7, 2.2, 2.6, G_MAX]    # The g values of the sweep
CSV_NAME = "sens_wet_gasflow_w9_operating.csv"
STAGE = os.path.join(common.DATA, "op_wet_W9_points.json")


def fold_guard(row):
    """
    If the bed ends colder than 900 K, that row is not valid
    """
    if row.get("valid") and rlo.num(row, "T_solid_out") < 900.0:
        row["valid"] = False
        row["solver_status"] = "off branch"
        row["validation_issues"] = "off branch T_sol < 900 K"
    return row


def solve_g(g):
    
    # Gas flow x g, steam / g, lambda_steam stays at 1.244
    y = round(lc.BASE_Y / g, 8)
    row = lc.cold_point("gas_scale", g, ywater=y,
                        gas_flow=lc.BASE_FLOW * g, solid_flow=lc.BASE_SOLID,
                        lamreq=lc.LAM_WET0, lamkey="lambda_steam",
                        reactor="wet")
    if not row.get("valid"):
        row = lc.cold_point("gas_scale", g, ywater=y,
                            gas_flow=lc.BASE_FLOW * g,
                            solid_flow=lc.BASE_SOLID,
                            lamreq=lc.LAM_WET0, lamkey="lambda_steam",
                            reactor="wet", ncont=40)
    return fold_guard(row)


def main():
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    # The wet base case g = 1
    anchor = rlo.cold(1173.9, knob="T_solid", reactor="wet",
                      log=os.path.join(gs.LOGDIR, "op_wet_W9_anchor.log"))
    anchor_row = dict(anchor)
    anchor_row["knob"] = "gas_scale"
    anchor_row["value"] = 1.0
    anchor_row["lambda_requested"] = rlo.num(anchor, "lambda_steam")

    rows = []
    # One cold solve per grid value
    for g in GRID:
        if abs(g - 1.0) > 1e-9:
            rows.append(solve_g(g))
            with open(STAGE, "w") as f:
                json.dump(rows, f, indent=1)
    rows.append(anchor_row)
    with open(STAGE, "w") as f:
        json.dump(rows, f, indent=1)

    lc.bootstrap_csv(CSV_NAME, template="sens_wet_T_gas_operating.csv")
    lc.merge_or_force(CSV_NAME, "value", STAGE, "W9")


if __name__ == "__main__":
    main()
