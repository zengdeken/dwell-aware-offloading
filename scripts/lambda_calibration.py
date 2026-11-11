"""Fixed-penalty lambda calibration: the P0 physics, the
reward scale and the contracts all changed since fixed_penalty=5 was set,
so the classical baseline must be re-calibrated on an INDEPENDENT
validation seed before any B/D retrain.

Pre-specified selection rules (fixed before the scan, review wording):
  1. prefer contract_stationary=true AND approach met (eta >= [0.35, 0.50]);
  2. if several qualify, take the LOWEST cost;
  3. if none qualify, take the lowest violation AND report the fixed-penalty
     baseline calibration failure.

Scan: lambda_f in {5, 20, 50, 100, 200}, cell-B mechanism (fixed reward +
constant aging), independent seed 9999 (disjoint from the training seeds),
600 episodes, stochastic steady-state evaluation.

Usage:
  python scripts/lambda_calibration.py
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import evaluate, train

LAMBDA_GRID = [5.0, 20.0, 50.0, 100.0, 200.0]
CALIB_SEED = 9999          # independent of the 1234/2234/3234 training seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--time_slots", type=int, default=100)
    ap.add_argument("--seed", type=int, default=CALIB_SEED)
    ap.add_argument("--out", type=str,
                    default="results/lambda_calibration/calibration.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    records = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            records = {r["key"]: r for r in json.load(f)}

    for lam in LAMBDA_GRID:
        key = f"lam{lam:g}"
        if key in records:
            print(f"[calib] skip {key} (done)", flush=True)
            continue
        cfg = Params().finalize()
        cfg.reward_mode = "fixed"
        cfg.aging_mode = "constant"
        cfg.fixed_penalty = lam
        cfg.episodes = args.episodes
        cfg.time_slots = args.time_slots
        cfg.seed = args.seed
        cfg.run_name = f"calibB_{key}"
        train(cfg)
        s = evaluate(cfg)   # stochastic main mode, steady-state burn-in
        e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
        rec = {
            "key": key, "lambda_f": lam, "seed": args.seed,
            "cost": s["cost"], "violation": s["violation"],
            "tier_completion": s["tier_completion"],
            "tier_norm_delay": s["tier_norm_delay"],
            "tier_starvation_rate": s["tier_starvation_rate"],
            "tier_p95_norm_delay": s["tier_p95_norm_delay"],
            "physical_stationary": s.get("physical_stationary"),
            "price_stationary": s.get("price_stationary"),
            "contract_stationary": s.get("contract_stationary"),
            "price_z_slopes_per_tier": s.get("price_z_slopes_per_tier"),
            "price_y_slopes_per_tier": s.get("price_y_slopes_per_tier"),
            "approach_met": bool(e1 >= 0.35 and e2 >= 0.50),
            "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                        and e2 >= cfg.eta_min[1]),
        }
        records[key] = rec
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(records.values()), f, indent=2)
        os.replace(tmp, args.out)
        print(f"[calib] {key}: viol={rec['violation']:.4f} "
              f"eta=[{e1:.4f},{e2:.4f}] cost={rec['cost']:.3f} "
              f"contract_stationary={rec['contract_stationary']} "
              f"approach={rec['approach_met']}", flush=True)

    # ---- pre-specified selection ----
    print("\n[calib] selection (pre-specified rules):")
    qualified = [r for r in records.values()
                 if r["contract_stationary"] and r["approach_met"]]
    if qualified:
        best = min(qualified, key=lambda r: r["cost"])
        reason = ("rule 1+2: contract-stationary and approach met; "
                  "lowest cost among qualified")
    else:
        best = min(records.values(), key=lambda r: r["violation"])
        reason = ("rule 3: NO lambda achieved contract-stationary + approach; "
                  "lowest violation chosen - FIXED-PENALTY BASELINE "
                  "CALIBRATION FAILURE must be reported")
    print(f"  selected lambda_f = {best['lambda_f']:g} ({reason})")
    print(f"  viol={best['violation']:.4f} eta={best['tier_completion']} "
          f"cost={best['cost']:.3f}")


if __name__ == "__main__":
    main()
