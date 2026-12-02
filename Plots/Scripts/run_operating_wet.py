"""
Wet operating sweeps at the baseline: lambda_steam, y_H2O, T_gas, T_solid
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo

gs.DP_MM = 0.28  # mm
ANCHOR_T = 1173.9   # The untouched base case 

# The sweep families. Ech family: the grid of values, the base value and temperature min 
FAMILIES = {
    "W4": {"knob": "lambda_steam",
           "csv": "sens_wet_lambda_steam_operating.csv",
           "grid": [2.481, 1.861, 1.240, 1.116, 1.054, 0.992],
           "base": 1.240, "tmin": 1050.0},
    "W4b": {"knob": "y_H2O",
            "csv": "sens_wet_y_H2O_operating.csv",
            "grid": [0.99, 0.75, 0.5, 0.25, 0.1, 0.05],
            "base": 0.99, "tmin": 1000.0},
    "W5a": {"knob": "T_gas",
            "csv": "sens_wet_T_gas_operating.csv",
            "grid": [1223, 1173.9, 1123, 1073, 1050, 1023, 973, 950,
                     900, 923],
            "base": 1050.0, "tmin": None},   
    "W5b": {"knob": "T_solid",
            "csv": "sens_wet_T_solid_operating.csv",
            "grid": [1223, 1173.9, 1123, 1073, 973, 923, 1023],
            "base": 1173.9, "tmin": None},   
    "W6": {"knob": "throughput",
           "csv": "sens_wet_throughput_operating.csv",
           "grid": [2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5],
           "base": 1.0, "tmin": 1050.0},
}
#Solved rows of each family (JSON)
STAGE = {k: os.path.join(common.DATA, f"op_wet_{k}_points.json")
         for k in FAMILIES}


def fold_guard(row, tmin):
    """
    If the bed ends colder than tmin, that row is not valid
    """
    if tmin is not None and row.get("valid") \
            and rlo.num(row, "T_solid_out") < tmin:
        row["valid"] = False
        row["validation_issues"] = "off branch T_sol < tmin"
        row["solver_status"] = "off branch"
    return row


def dedupe_rows(rows):
    """
    One row per value, if a value repeats, the valid one is saved
    """
    by_val = {}
    for r in rows:
        k = float(r["value"])
        if k not in by_val or (r.get("valid") and not by_val[k].get("valid")):
            by_val[k] = r
    return sorted(by_val.values(), key=lambda r: float(r["value"]))


def solve_family(name, spec, anchor):
    """
    Solve one wet family value by value
    """
    rows = []
    knob = spec["knob"]

    def one(v):
        """
        One point: the base row at the base value, else is a cold solve
        """
        if v == spec["base"]:
            row = dict(anchor)
            row["value"] = v
            row["knob"] = knob
            return row
        log = os.path.join(gs.LOGDIR, f"op_wet_{name}_{v:g}.log")
        row = rlo.cold(v, knob=knob, log=log, reactor="wet")
        if not row.get("valid"):
            row = rlo.cold(v, knob=knob, ncont=40,
                           log=log.replace(".log", "_n40.log"),
                           reactor="wet")
        return fold_guard(row, spec["tmin"])

    for v in spec["grid"]:
        rows.append(one(v))
    rows = dedupe_rows(rows)
    with open(STAGE[name], "w") as f:
        json.dump(rows, f, indent=1)
    rlo.write_operating_csv(spec["csv"], rows)
    return rows


def main():
    """
    Run every family in FAMILIES
    """
    only = sys.argv[1] if len(sys.argv) > 1 else None
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    anchor = rlo.cold(ANCHOR_T, knob="T_solid", reactor="wet",
                      log=os.path.join(gs.LOGDIR,
                                       "op_wet_anchor.log"))

    for name, spec in FAMILIES.items():
        if only and name != only:
            continue
        solve_family(name, spec, anchor)


if __name__ == "__main__":
    main()
