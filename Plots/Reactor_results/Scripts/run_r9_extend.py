"""
R9 extension, the R9 sweep stops at u0/umf = 40,
this script expands it to 60 without re solving the
R9 points that already converged
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import gather_sensitivity as gs
import run_r9_lam3 as r9
import lam3_common as lc

UMF_HI_EXT = 60.0  # Up to what value this sweep goes, u0/umf = 60
EXT_GRID = [1.1, 1.2, 1.4, 1.5, round(UMF_HI_EXT / lc.UMF_LAM3, 6)] # The extra g values


def solve_g(g):
    """
    One extra point, same cold solve as run_r9_lam3
    """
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

    with open(r9.STAGE) as f:
        rows = json.load(f)
    have = {float(r["value"]) for r in rows}

    # Same flow x g, out to u0/umf = 60
    new_rows = []
    for g in EXT_GRID:
        if not any(abs(g - h) < 1e-9 for h in have):
            new_rows.append(solve_g(g))
    rows.extend(new_rows)
    with open(r9.STAGE, "w") as f:
        json.dump(rows, f, indent=1)

    lc.merge_or_force(r9.CSV_NAME, "value", r9.STAGE, "R9ext")


if __name__ == "__main__":
    main()
