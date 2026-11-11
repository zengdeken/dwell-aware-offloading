#!/bin/bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter
KP=20; KI=1; KD=4
for S in 2234 3234; do
  echo "=== pid full seed=$S start $(date) ==="
  $PY scripts/pid_lagrangian_baseline.py --lambda0 50 --kp $KP --ki $KI --kd $KD --seed $S
  echo "=== pid full seed=$S done $(date) ==="
done
echo PID_FULL_REST_DONE $(date)
