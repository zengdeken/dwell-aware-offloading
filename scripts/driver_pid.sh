#!/bin/bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export VECLIB_MAXIMUM_THREADS=8
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter

declare -A G=( [a]="8 0.3 1.5" [b]="20 1 4" )
for T in a b; do
  read KP KI KD <<< "${G[$T]}"
  echo "=== pid tune $T kp=$KP ki=$KI kd=$KD start $(date) ==="
  $PY scripts/pid_lagrangian_baseline.py --lambda0 50 --kp $KP --ki $KI --kd $KD --episodes_per_contract 250 --seed 1234 --tag tune$T
done
echo PID_TUNE_DONE $(date)
read BK BI BD < <($PY scripts/select_pid.py)
echo "=== chosen gains: kp=$BK ki=$BI kd=$BD ==="
for S in 1234 2234 3234; do
  echo "=== pid full seed=$S start $(date) ==="
  $PY scripts/pid_lagrangian_baseline.py --lambda0 50 --kp $BK --ki $BI --kd $BD --seed $S
  echo "=== pid full seed=$S done $(date) ==="
done
echo PID_ALL_DONE $(date)
