"""
Cold solves of the reduction lambda_H2 grid, and the operating
CSVs the figures read
"""
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs

gs.DP_MM = 0.28  # mm

BASE_LAM = 1.580952175893537   # The reduction lamdbda base case match

# The lambda_H2 sweep, one cold solve per value
GRID = [0.8, 1.0, 1.1, 1.25, 1.4, BASE_LAM, 1.75, 2.0, 2.5,
        3.9524, 4.7429, 5.0]
CSV_NAME = "sens_reduction_lambda_H2_operating_refined.csv"
STAGE = os.path.join(common.DATA, "op_reduction_lambda_H2_points.json")
OP_LOG = os.path.join(gs.LOGDIR, "op_reduction_lambda_H2_{tag}.log")


def num(row, key):
    """Forgives missing keys"""
    v = row.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def cold(value, ncont=None, knob="lambda_H2", log=None, reactor="reduction"):
    """
    One cold solve of one knob value
    """
    if log is None:
        log = OP_LOG.format(tag=f"{value:g}" + ("_n40" if ncont else ""))
    cmd = [sys.executable, gs.RUNNER_COLD, "--reactor", reactor,
           "--knob", knob, "--value", str(value), "--dp", str(gs.DP_MM)]
    if ncont:
        cmd += ["--ncont", str(ncont)]
    stub = {"reactor": reactor, "knob": knob, "value": value,
            "path": "cold", "valid": False, "log_path": log}
    if knob in ("lambda_H2", "lambda_steam"):
        stub["lambda_requested"] = value
    try:
        with open(log, "w") as lf:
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
    row["log_path"] = log
    # The extra columns the operating CSVs carry, rebuilt from the row
    if reactor == "reduction":
        row["net_H2_consumption"] = (num(row, "n_in_H2")
                                     - num(row, "n_out_H2"))
    row["termination_condition"] = row.get("term")
    row["validation_ok"] = bool(row.get("valid"))
    if row.get("valid"):
        row["validation_issues"] = ""
        row["solver_status"] = "optimal_valid"
    elif "optimal" not in str(row.get("term")):
        row["validation_issues"] = "not optimal"
        row["solver_status"] = "not optimal"
    else:
        row["validation_issues"] = "not valid"
        row["solver_status"] = "not valid"
    return row


# Extra columns so all the CVs have the same columns
OPERATING_EXTRA_FIELDS = ["steam_utilization", "O2_utilization",
                          "lambda_O2", "lambda_steam"]


def extended_operating_fields():
    """
    The names of the columns of the operating CSV
    """
    import csv as _csv
    with open(os.path.join(common.DATA, CSV_NAME), newline="") as f:
        fields = list(_csv.DictReader(f).fieldnames)
    return fields + [c for c in OPERATING_EXTRA_FIELDS
                     if c not in fields]


def write_operating_csv(csv_name, rows):
    """
    Rewrite one CSV from its staged rows, keeping the same columns
    Invalid rows are excluded from the plots
    """
    fields = extended_operating_fields()
    with open(os.path.join(common.DATA, csv_name), "w", newline="") as f:
        import csv as _csv
        w = _csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: num(r, "value")))


def merge(force=False, csv_name=CSV_NAME, key="lambda_requested",
          stage=STAGE):
    """
    New rows replace the old ones by their key value
    """
    with open(stage) as f:
        new_rows = json.load(f)
    dead = [r for r in new_rows if not r.get("valid")]
    if dead and not force:
        sys.exit(f"{len(dead)} invalid rows")
    path = os.path.join(common.DATA, csv_name)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        old_rows = list(reader)
    by_lam = {num(r, key): r for r in old_rows
              if r.get(key) not in (None, "")}
    for r in new_rows:
        lam = num(r, key)
        by_lam[lam] = r
    merged = sorted(by_lam.values(), key=lambda r: num(r, key))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)


def main():
    argv = sys.argv[1:]
    if "--merge-only" in argv:
        merge(force="--force" in argv)
        return
    common.ensure_dirs()
    os.makedirs(gs.LOGDIR, exist_ok=True)

    anchor = cold(BASE_LAM)

    rows = []
    for v in GRID:
        if v == BASE_LAM:
            row = anchor
        else:
            row = cold(v)
            if not row.get("valid"):
                row = cold(v, ncont=40)
        rows.append(row)
        with open(STAGE, "w") as f:
            json.dump(rows, f, indent=1)

    merge(force="--force" in argv)


if __name__ == "__main__":
    main()
