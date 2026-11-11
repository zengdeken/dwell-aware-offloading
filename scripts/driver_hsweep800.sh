#!/bin/bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export VECLIB_MAXIMUM_THREADS=8
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter

for S in 1234 2234 3234; do
  echo "=== H800 seed=$S start $(date) ==="
  $PY scripts/joint_fixed_baseline.py --lambda_f 50 --seed $S --time_slots 800 --episodes_per_contract 125 --contract_block_episodes 1 --out_root results/hsweep_H800
  echo "=== H800 seed=$S done $(date) ==="
done
echo HSWEEP800_ALL_DONE $(date)
