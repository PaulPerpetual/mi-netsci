#!/bin/bash
export MNIST_NPZ=/home/claude/data_mnist/mnist.npz OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
one() { s=$1; mkdir -p /home/claude/work/runs/seed$s; cd /home/claude/work/runs/seed$s
  [ -f results/main_mnist.json ] || python3 /home/claude/work/run_main.py --data mnist --hidden 128 128 --seed $s > main.log 2>&1
  python3 /home/claude/work/run_backdoor.py --data mnist --hidden 128 128 --seed $s > backdoor.log 2>&1; echo "seed $s done"; }
export -f one
rm -f /home/claude/work/runs/seed0/results/main_mnist.json.skip
seq 0 9 | xargs -P 2 -I{} bash -c 'one {}'
