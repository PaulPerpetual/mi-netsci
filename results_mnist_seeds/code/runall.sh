#!/bin/bash
# MNIST, MLP 128-128, seeds 0-9: run_main.py, run_backdoor.py and backdoor_ext.py, two seeds at a time. From the repo root:
#   bash results_mnist_seeds/code/runall.sh
# Output: results_mnist_seeds/per_seed/seedN/{main_mnist,backdoor_mnist,backdoor_ext}.json and *.log;
#   the figures of run_main.py / run_backdoor.py go to results_mnist_seeds/per_seed/seedN/results/figures/.
# run_main.py is skipped for seeds that already have main_mnist.json.
# The original runs loaded MNIST from a local copy (MNIST_NPZ, see model_py_local_mnist.patch); src/ uses OpenML.
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
REPO=$(pwd)
[ -f "$REPO/run_main.py" ] || { echo "run from the repo root"; exit 1; }
one() { s=$1; d=$REPO/results_mnist_seeds/per_seed/seed$s; mkdir -p "$d"; cd "$d" || return 1
  if [ ! -f main_mnist.json ]; then
    python3 "$REPO/run_main.py" --data mnist --hidden 128 128 --seed "$s" > main.log 2>&1 && mv results/main_mnist.json .
  fi
  python3 "$REPO/run_backdoor.py" --data mnist --hidden 128 128 --seed "$s" > backdoor.log 2>&1 && mv results/backdoor_mnist.json .
  python3 "$REPO/results_mnist_seeds/code/backdoor_ext.py" "$s" > backdoor_ext.log 2>&1
  echo "seed $s done"; }
export -f one; export REPO
seq 0 9 | xargs -P 2 -I{} bash -c 'one {}'
