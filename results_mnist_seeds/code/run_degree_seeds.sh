#!/bin/bash
# Degree check on MNIST 128-128 for seeds 0-9, five at a time, from the repo root:
#   bash results_mnist_seeds/code/run_degree_seeds.sh
# Output: results_mnist_seeds/per_seed/seedN/degree_mnist.json and .../seedN/figures/degree_mnist.png
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
one() { s=$1; d=results_mnist_seeds/per_seed/seed$s
  python3 run_degree_check.py --data mnist --hidden 128 128 --seed $s --outdir $d --figdir $d/figures \
    > $d/degree.log 2>&1 && echo "seed $s done" || echo "seed $s FAILED"; }
export -f one
printf "%s\n" 0 1 2 3 4 5 6 7 8 9 | xargs -P 5 -I{} bash -c 'one {}'
