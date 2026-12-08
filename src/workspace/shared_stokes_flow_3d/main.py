"""
main.py — run the PIGP pipeline.

    python main.py --shape cylinder -v            # full run (supercomputer)
    python main.py --shape cylinder -v --local    # small run to check everything on a PC
"""

import argparse

from data_prep import DataPrep, SHAPES
from k_matrix import KMatrix


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PIGP pipeline.")
    p.add_argument("--shape", choices=SHAPES, required=True)
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--local", "--shiity_pc", action="store_true",
                   help="Small run to check the pipeline on a local PC.")
    return p


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)

    # 1) Data preparation
    dp = DataPrep(args.shape, verbose=args.verbose)
    points = dp.run()

    # 2) K matrix
    km = KMatrix(points, eta=dp.η, L=dp.L, FBODY=dp.FBODY,
                 local=args.local, verbose=args.verbose)
    K = km.run()            # default theta for now; pass the optimized theta later

    return dp, km, K


if __name__ == "__main__":
    main()