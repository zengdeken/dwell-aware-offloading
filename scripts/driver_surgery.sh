#!/bin/bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export VECLIB_MAXIMUM_THREADS=8
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter

for S in 1234 2234 3234; do
  echo "=== surgery seed=$S start $(date) ==="
  $PY scripts/gradsurgery_baseline.py --lambda_f 50 --seed $S
  echo "=== surgery seed=$S done $(date) ==="
done
echo SURGERY_ALL_DONE $(date)
