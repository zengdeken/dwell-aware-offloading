#!/bin/bash
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter
read KP KI KD < <($PY scripts/select_pid.py)
echo "pid full gains: kp=$KP ki=$KI kd=$KD"
$PY scripts/pid_lagrangian_baseline.py --lambda0 50 --kp $KP --ki $KI --kd $KD --seed 1234
echo "PID_FULL_1234_DONE $(date)"
