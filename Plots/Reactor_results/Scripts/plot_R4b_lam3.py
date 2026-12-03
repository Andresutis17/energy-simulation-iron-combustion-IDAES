"""
R4 figure at the lambda_H2 = 3 baseline
Stoichiometry lever at fixed flow, range lambda 0.5 - 3.03
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from plot_R4_operating_reduction import num, operating_figure, valid_rows

CSV_NAME = "sens_reduction_y_H2_lam3_operating.csv"
BASE_LAM = 3.0


def main():
    common.apply_style()
    # Lambda = 3 stoichiometry rows, from the sweep CSV
    rows = common.load_csv(CSV_NAME)
    ok = valid_rows(rows)
    ok.sort(key=lambda r: num(r, "lambda_H2"))
    operating_figure(ok, "lambda_H2", BASE_LAM,
                     "Baseline operating point, "
                     r"$\lambda_{H_2}=3$",
                     r"$\lambda_{H_2}$ (via H$_2$ mole fraction)",
                     "R4b_operating_yH2_lam3",
                     gamma=True,
                     vlines=[(1.0, r"Stoichiometric feed, "
                                   r"$\lambda_{H_2}=1$")])


if __name__ == "__main__":
    main()
