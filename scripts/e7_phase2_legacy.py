"""E7 phase 2: uniform 1000-episode budget.

  A/C: resume their 600-episode runs to 1000 (bit-exact resume, same
       budget as B/D; the original 600-run config is archived first)
  B/D: retrained from scratch with the CALIBRATED lambda_f = 20
       (independent-seed scan, pre-specified selection rules)
  E  : stays at 600 as the efficiency-floor reference (not in step 3)

Results append to results/e7_pilot/phase2_1000.json with the same
metadata fields (contract wording, stationarity decomposition, config
signature); existing keys are skipped.

Usage:
  python scripts/e7_phase2.py --episodes 1000
"""

import sys as _sys

# DEPRECATED (review provenance blocker): this legacy version resumed the
# pilot runs IN PLACE and overwrote their 600-episode artifacts. It must
# never be executed. Use scripts/e7_phase2_v2.py instead.
print("ERROR: e7_phase2_legacy.py resumes pilot runs in place and "
      "overwrites their artifacts. Use scripts/e7_phase2_v2.py.",
      file=_sys.stderr)
_sys.exit(1)

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import evaluate, train

SELECTED_LAMBDA = 20.0     # frozen by scripts/lambda_calibration.py
SEEDS = [1234, 2234, 3234]


def cfg_signature(cfg):
    d = {
        "devices": cfg.devices, "tasks_per_slot": cfg.tasks_per_slot,
        "tiers": cfg.tiers, "protected_low": cfg.protected_low,
        "edge_freq": cfg.edge_freq, "delta": cfg.delta,
        "eta_min": cfg.eta_min, "t_max": cfg.t_max,
        "reserve_alpha": cfg.reserve_alpha,
        "lambda_phy": cfg.lambda_phy, "V": cfg.V,
        "reward_mode": cfg.reward_mode, "aging_mode": cfg.aging_mode,
        "beta_0": cfg.beta_0, "kappa_a": cfg.kappa_a,
        "reward_scale_factor": cfg.reward_scale_factor,
        "episodes": cfg.episodes, "time_slots": cfg.time_slots,
        "update_every": cfg.update_every,
        "actor_lr": cfg.actor_lr, "critic_lr": cfg.critic_lr,
        "actor_grad_clip": cfg.actor_grad_clip,
        "critic_grad_clip": cfg.critic_grad_clip,
        "policy_mode": cfg.policy_mode,
        "min_burn_slots": cfg.min_burn_slots,
        "max_burn_slots": cfg.max_burn_slots,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def eval_metadata(cfg, s):
    e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
    return {
        "approach_met": bool(e1 >= 0.35 and e2 >= 0.50),
        "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                    and e2 >= cfg.eta_min[1]),
        "eta_margin": [e1 - cfg.eta_min[0], e2 - cfg.eta_min[1]],
        "cfg_signature": cfg_signature(cfg),
    }


def record_from(key, cell, mode, aging, seed, cfg, s, t0, resumed):
    return {
        "key": key, "cell": cell, "reward_mode": mode, "aging_mode": aging,
        "seed": seed, "episodes": cfg.episodes, "resumed": resumed,
        "fixed_penalty": cfg.fixed_penalty,
        "cost": s["cost"], "violation": s["violation"],
        "tier_completion": s["tier_completion"],
        "tier_norm_delay": s["tier_norm_delay"],
        "tier_p95_norm_delay": s["tier_p95_norm_delay"],
        "tier_starvation_rate": s["tier_starvation_rate"],
        "tier_utility": s["tier_utility"],
        "gate_rate": s.get("offload_gate_rate"),
        "conditional_rho_mean": s.get("conditional_rho_mean"),
        "all_local_device_rate": s.get("all_local_device_rate"),
        "physical_stationary": s.get("physical_stationary"),
        "price_stationary": s.get("price_stationary"),
        "contract_stationary": s.get("contract_stationary"),
        "price_z_slopes_per_tier": s.get("price_z_slopes_per_tier"),
        "price_y_slopes_per_tier": s.get("price_y_slopes_per_tier"),
        "local_queue_slopes_per_device": s.get("local_queue_slopes_per_device"),
        "burn_stable": s.get("burn_stable"),
        "non_stationary": s.get("non_stationary"),
        "total_burn_slots": s.get("total_burn_slots"),
        **eval_metadata(cfg, s),
        "wall_minutes": round((time.time() - t0) / 60.0, 1),
    }


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--time_slots", type=int, default=100)
    ap.add_argument("--out", type=str,
                    default="results/e7_pilot/phase2_1000.json")
    args = ap.parse_args()

    records = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            records = {r["key"]: r for r in json.load(f)}
    print(f"[phase2] target {args.episodes} episodes; "
          f"{len(records)} records done", flush=True)

    # ---- A/C: resume the 600-episode runs to the uniform budget ----
    for label, mode, aging in [("A_vq_agingvq", "vq", "vq"),
                               ("C_vq_agingconst", "vq", "constant")]:
        for seed in SEEDS:
            key = f"{label}_lamNA_s{seed}_e{args.episodes}"
            if key in records:
                print(f"[phase2] skip {key} (done)", flush=True)
                continue
            src = os.path.join("results", f"e7p_{label}_s{seed}")
            cfg = Params.load(os.path.join(src, "config.json"))
            cfg.episodes = args.episodes
            cfg.time_slots = args.time_slots
            cfg.run_name = f"e7p_{label}_s{seed}"       # resume in place
            # archive the 600-run config for provenance (train() overwrites)
            if not os.path.exists(os.path.join(src, "config_600.json")):
                shutil.copy(os.path.join(src, "config.json"),
                            os.path.join(src, "config_600.json"))
            cfg = cfg.finalize()
            t0 = time.time()
            train(cfg, resume=True)
            s = evaluate(cfg)
            rec = record_from(key, label, mode, aging, seed, cfg, s, t0,
                              resumed=True)
            records[key] = rec
            atomic_write(args.out, list(records.values()))
            print(f"[phase2] done {key}: viol={rec['violation']:.4f} "
                  f"eta={rec['tier_completion']} strict="
                  f"{rec['strict_contract_met']}", flush=True)

    # ---- B/D: retrain from scratch with the calibrated lambda ----
    for label, mode, aging in [("B_fixed_agingconst", "fixed", "constant"),
                               ("D_fixed_agingvq", "fixed", "vq")]:
        for seed in SEEDS:
            key = f"{label}_lam{SELECTED_LAMBDA:g}_s{seed}_e{args.episodes}"
            if key in records:
                print(f"[phase2] skip {key} (done)", flush=True)
                continue
            cfg = Params().finalize()
            cfg.reward_mode = mode
            cfg.aging_mode = aging
            cfg.fixed_penalty = SELECTED_LAMBDA
            cfg.episodes = args.episodes
            cfg.time_slots = args.time_slots
            cfg.seed = seed
            cfg.run_name = f"e7p2_{label}_lam{SELECTED_LAMBDA:g}_s{seed}"
            cfg = cfg.finalize()
            t0 = time.time()
            train(cfg)
            s = evaluate(cfg)
            rec = record_from(key, label, mode, aging, seed, cfg, s, t0,
                              resumed=False)
            records[key] = rec
            atomic_write(args.out, list(records.values()))
            print(f"[phase2] done {key}: viol={rec['violation']:.4f} "
                  f"eta={rec['tier_completion']} strict="
                  f"{rec['strict_contract_met']}", flush=True)

    print(f"[phase2] complete: {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
