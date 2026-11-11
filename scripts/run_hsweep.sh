#!/bin/bash
PY=/root/miniconda3/envs/mec_gpu/bin/python
cd /root/autodl-tmp/contract_debt_filter
for H in 200 400 800; do
  for S in 1234 2234 3234; do
    E=$((100000 / H))
    echo "=== H=$H seed=$S eps=$E start $(date) ==="
    $PY scripts/joint_fixed_baseline.py --lambda_f 50 --seed $S \
      --time_slots $H --episodes_per_contract $E \
      --contract_block_episodes 1 --out_root results/hsweep_H$H
    echo "=== H=$H seed=$S done $(date) ==="
  done
done
echo "ALL_HSWEEP_DONE $(date)"
