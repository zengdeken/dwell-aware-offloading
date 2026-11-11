"""Re-evaluate all E7-pilot runs with the decomposed-stationarity
evaluator: every evaluation.json gains
physical_stationary / price_stationary / contract_stationary and the
per-tier / per-device final burn-window slopes.

Usage:
  python scripts/reeval_pilot.py            # re-eval every e7p_* run
  python scripts/reeval_pilot.py --keys A_vq_agingvq_s1234
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=str, default=None,
                    help="comma-separated run keys; default = all e7p_*")
    ap.add_argument("--eval_episodes", type=int, default=None)
    args = ap.parse_args()

    if args.keys:
        keys = [k.strip() for k in args.keys.split(",")]
    else:
        keys = sorted(os.path.basename(p)
                      for p in glob.glob(os.path.join("results", "e7p_*")))
    print(f"[reeval] {len(keys)} run(s)")
    for key in keys:
        cfg_path = os.path.join("results", key, "config.json")
        if not os.path.exists(cfg_path):
            print(f"[reeval] skip {key} (no config)")
            continue
        cfg = Params.load(cfg_path)
        cfg.run_name = key
        if args.eval_episodes:
            cfg.eval_episodes = args.eval_episodes
        cfg = cfg.finalize()
        s = evaluate(cfg)
        print(f"[reeval] {key}: physical={s['physical_stationary']} "
              f"price={s['price_stationary']} "
              f"contract={s['contract_stationary']} "
              f"Z slopes={['%.3f' % x for x in s['price_z_slopes_per_tier']]} "
              f"Y slopes={['%.3f' % x for x in s['price_y_slopes_per_tier']]}",
              flush=True)


if __name__ == "__main__":
    main()
