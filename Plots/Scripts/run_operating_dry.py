"""
Dry operating sweeps at the dry baseline: lambda_O2, y_O2, T_gas, and T_solid
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_lambda_operating as rlo

gs.DP_MM = 0.28  #mm

# Lab feeds. The industrial flows scaled by the column area ratio
AREA_RATIO = (0.054 / 6.5) ** 2
BASE_FLOW = 960.0 * AREA_RATIO
BASE_SOLID = 10.0 * AREA_RATIO

BASE_LAM_O2 = (BASE_FLOW * 0.21
               / (0.75 * (BASE_SOLID / 0.055845)))  # Raw feed basis

# The sweep families, one knob each one: lambda_O2, y_O2, T_gas, T_solid, throughput
FAMILIES = {
    "D4": {"knob": "lambda_O2",
           "csv": "sens_dry_lambda_O2_operating.csv",
           # The first value must be the base lambda_O2
           "values": [BASE_LAM_O2]
                     + [BASE_LAM_O2 * f
                        for f in (1.1, 1.2, 1.3, 1.4, 1.5, 2.0)]
                     + [BASE_LAM_O2, 1.25, 1.0, 0.75, 0.5],
           "timeout": 7200},
    "D4b": {"knob": "y_O2",
            "csv": "sens_dry_y_O2_operating.csv",
            "values": [0.21, 0.18, 0.175, 0.15, 0.12, 0.10, 0.08, 0.21],
            "timeout": 5400},
    "D5a": {"knob": "T_gas",
            "csv": "sens_dry_T_gas_operating.csv",
            # Small steps, a big jump between values breaks the continuation
            "values": [600, 625, 650, 675, 700, 725, 750, 775, 800,
                       825, 850, 873, 875, 898, 900, 923, 948, 973,
                       998, 1023, 1048, 1073, 1098, 1123, 1148, 1173,
                       1173.9, 1198.9, 1223, 600],
            "timeout": 10800},
    "D5b": {"knob": "T_solid",
            "csv": "sens_dry_T_solid_operating.csv",
            "values": [1073, 1023, 973, 923, 1073, 1123, 1173.9],
            "timeout": 5400},
    "D6": {"knob": "throughput",
           "csv": "sens_dry_throughput_operating.csv",
           "values": [1.0, 1.1, 1.0, 0.9, 0.75, 0.65, 0.55, 1.0],
           "timeout": 5400},
}
STAGE = {k: os.path.join(common.DATA, f"op_dry_{k}_points.json")
         for k in FAMILIES}


def dedupe_rows(rows):
    """
    One row per value. If a value repeats, keep the valid one
    """
    by_val = {}
    for r in rows:
        k = float(r["value"])
        if k not in by_val or (r.get("valid") and not by_val[k].get("valid")):
            by_val[k] = r
    return sorted(by_val.values(), key=lambda r: float(r["value"]))


def run_family(name, spec):
    """
    Gives the family values to the dry runner, one process
    """
    values = ",".join(repr(float(v)) for v in spec["values"])
    log = os.path.join(gs.LOGDIR, f"op_dry_{name}.log")
    cmd = [sys.executable, os.path.join(common.HERE, "runner_dry_sens.py"),
           "--knob", spec["knob"], "--values", values,
           "--dp", str(gs.DP_MM)]
    rows = []
    try:
        with open(log, "w") as lf:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf,
                               timeout=spec["timeout"], cwd=common.HERE,
                               text=True, check=False)
        for ln in p.stdout.splitlines():
            if ln.startswith("POINT "):
                try:
                    rows.append(json.loads(ln[6:]))
                except json.JSONDecodeError:
                    pass
    except subprocess.TimeoutExpired as exc:
        if exc.stdout:
            for ln in exc.stdout.splitlines() if isinstance(
                    exc.stdout, str) else []:
                if ln.startswith("POINT "):
                    try:
                        rows.append(json.loads(ln[6:]))
                    except json.JSONDecodeError:
                        pass
    rows = dedupe_rows(rows)
    for r in rows:
        r.setdefault("lambda_requested", r.get("lambda_O2"))
    with open(STAGE[name], "w") as f:
        json.dump(rows, f, indent=1)
    return rows


def main():
    """
    Run every family in FAMILIES
    """
    only = sys.argv[1] if len(sys.argv) > 1 else None
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    for name, spec in FAMILIES.items():
        if only and name != only:
            continue
        rows = dedupe_rows(run_family(name, spec))
        rlo.write_operating_csv(spec["csv"], rows)


if __name__ == "__main__":
    main()
