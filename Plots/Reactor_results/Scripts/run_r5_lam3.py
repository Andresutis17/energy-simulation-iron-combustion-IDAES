"""
Reduction inlet temperatures at lambda_H2 = 3. Gas side and solid side 
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo
import lam3_common as lc

# Inlet temperatures of the sweep, one grid per side gas, solid
T_GAS_GRID = [1223, 1173.9, 1123, 1073, 1050, 1023, 973, 923]
T_SOLID_GRID = [1223, 1173.9, 1123, 1073, 1023, 973, 923]

CSV_TG = "sens_reduction_T_gas_lam3_operating.csv"
CSV_TS = "sens_reduction_T_solid_lam3_operating.csv"
STAGE_TG = os.path.join(common.DATA, "op_reduction_T_gas_lam3_points.json")
STAGE_TS = os.path.join(common.DATA, "op_reduction_T_solid_lam3_points.json")


def solve_T(label, T):
    """
    One temperature point through the lam3 runner
    """
    # The sweep, one inlet temperature, lambda_H2 fix at 3
    row = lc.cold_point(label, T, tgas=T if label == "T_gas" else None,
                        tsolid=T if label == "T_solid" else None,
                        lamreq=lc.LAM3)
    if not row.get("valid"):
        row = lc.cold_point(label, T, tgas=T if label == "T_gas" else None,
                            tsolid=T if label == "T_solid" else None,
                            lamreq=lc.LAM3, ncont=40)
    return row


def run_family(label, grid, csv_name, stage):
    """
    Solve one grid and write its CSV 
    """
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    # lambda=3 state is one grid point, also Tg_in=1050 / Ts_in=1173.9
    anchor_T = 1050.0 if label == "T_gas" else 1173.9
    base_row = lc.read_frozen_lam3()
    anchor = dict(base_row)
    anchor["knob"] = label
    anchor["value"] = anchor_T

    rows = []
    # One solve per grid value, the base point goes in at the end
    for T in grid:
        if abs(T - anchor_T) > 1e-9:
            rows.append(solve_T(label, T))
            with open(stage, "w") as f:
                json.dump(rows, f, indent=1)
    rows.append(anchor)
    with open(stage, "w") as f:
        json.dump(rows, f, indent=1)

    lc.bootstrap_csv(csv_name)
    rlo.merge(csv_name=csv_name, key="value", stage=stage)


def main():
    run_family("T_gas", T_GAS_GRID, CSV_TG, STAGE_TG)
    run_family("T_solid", T_SOLID_GRID, CSV_TS, STAGE_TS)


if __name__ == "__main__":
    main()
