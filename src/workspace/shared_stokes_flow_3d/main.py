import argparse
from data_prep import DataPrep, SHAPES
from kernel_function import rbf3d

p = argparse.ArgumentParser()
# Data preparation
p.add_argument("--shape", choices=SHAPES, required=True)
p.add_argument("--verbose", "-v", action="store_true")

args = p.parse_args()

points = DataPrep(args.shape, verbose=args.verbose).run()

# K = BuildK(points, ..., verbose=args.verbose).run()   # same pattern for each module