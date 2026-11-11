"""E7 phase 2 v2: ALL FOUR
cells train FROM SCRATCH for 1000 episodes in FRESH directories under
results/e7_phase2/ — the pilot 600-episode directories are read-only
provenance and are never touched.

  A  vq reward       + price-driven aging   (full method)
  B  fixed penalty   + constant aging       (lambda_f = 20, calibrated on
                                            the independent seed 9999 via
                                            pre-specified rules)
  C  vq reward       + constant aging       (price only)
  D  fixed penalty   + vq-driven aging      (aging only, same lambda_f = 20)
  (E stays at the pilot 600 as the efficiency-floor reference)

Phase-2 questions:
  - does A's aging increment over C hold at 1000?
  - do the recalibrated B/D reach price stationarity?
  - does A strictly meet the contract in the majority of seeds?
  - does extended training cause oscillation/regression (seen in both
    resumed pilot seeds at 1000)?

Config signature includes fixed_penalty, seed, eval_seed, policy_mode,
episodes and schema_version (review blocker 3).

Usage:
  python scripts/e7_phase2_v2.py --episodes 1000
"""

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import evaluate, train

SELECTED_LAMBDA = 20.0     # frozen by scripts/lambda_calibration.py
SCHEMA_VERSION = "phase2-v2"
SEEDS = [1234, 2234, 3234]
ROOT = "results/e7_phase2"


def cfg_signature(cfg):
    """Extended signature (review blocker 3): must separate lambda values,
    seeds, evaluation mode and episode budget."""
    d = {
        "schema_version": SCHEMA_VERSION,
        "devices": cfg.devices, "tasks_per_slot": cfg.tasks_per_slot,
        "tiers": cfg.tiers, "protected_low": cfg.protected_low,
        "edge_freq": cfg.edge_freq, "delta": cfg.delta,
        "eta_min": cfg.eta_min, "t_max": cfg.t_max,
        "reserve_alpha": cfg.reserve_alpha,
        "lambda_phy": cfg.lambda_phy, "V": cfg.V,
        "reward_mode": cfg.reward_mode, "aging_mode": cfg.aging_mode,
        "beta_0": cfg.beta_0, "kappa_a": cfg.kappa_a,
        "fixed_penalty": cfg.fixed_penalty,
        "reward_scale_factor": cfg.reward_scale_factor,
        "episodes": cfg.episodes, "time_slots": cfg.time_slots,
        "update_every": cfg.update_every,
        "actor_lr": cfg.actor_lr, "critic_lr": cfg.critic_lr,
        "actor_grad_clip": cfg.actor_grad_clip,
        "critic_grad_clip": cfg.critic_grad_clip,
        "policy_mode": cfg.policy_mode,
        "eval_seed": cfg.eval_seed,
        "min_burn_slots": cfg.min_burn_slots,
        "max_burn_slots": cfg.max_burn_slots,
        "seed": cfg.seed,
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
                    default=os.path.join(ROOT, "phase2_results.json"))
    args = ap.parse_args()

    os.makedirs(ROOT, exist_ok=True)
    records = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            records = {r["key"]: r for r in json.load(f)}
    print(f"[phase2-v2] {args.episodes} episodes, from scratch, root={ROOT}; "
          f"{len(records)} records done", flush=True)

    for label, mode, aging, pen in [
            ("A_vq_agingvq", "vq", "vq", None),
            ("B_fixed_agingconst", "fixed", "constant", SELECTED_LAMBDA),
            ("C_vq_agingconst", "vq", "constant", None),
            ("D_fixed_agingvq", "fixed", "vq", SELECTED_LAMBDA)]:
        for seed in SEEDS:
            key = f"{label}_s{seed}_e{args.episodes}"
            # build cfg first: the skip decision requires the CURRENT
            # signature (review fix) - a stored record with a different
            # signature is re-run and overwritten, never reused
            cfg = Params().finalize()
            cfg.reward_mode = mode
            cfg.aging_mode = aging
            if pen is not None:
                cfg.fixed_penalty = pen
            cfg.episodes = args.episodes
            cfg.time_slots = args.time_slots
            cfg.seed = seed
            cfg.run_name = f"e7_phase2/{key}"   # isolated phase2 root
            cfg = cfg.finalize()
            sig = cfg_signature(cfg)
            run_dir = os.path.join("results", cfg.run_name)
            artifacts = ["config.json", "agent.pt", "train_state.pt",
                         "history.json", "evaluation.json"]
            artifacts_complete = all(
                os.path.exists(os.path.join(run_dir, f)) for f in artifacts)
            # skip ONLY when the stored signature matches AND every run
            # artifact exists (review fix: a metrics-only record with a
            # deleted artifacts directory is re-run, never skipped)
            if key in records and records[key].get("cfg_signature") == sig                     and artifacts_complete:
                print(f"[phase2-v2] skip {key} (done, signature match, "
                      f"artifacts complete)", flush=True)
                continue
            if key in records and not artifacts_complete:
                print(f"[phase2-v2] {key}: record exists but artifacts "
                      f"incomplete - re-running for full provenance",
                      flush=True)
            # recovery loop (review fix): resume from the periodic
            # checkpoint when one exists (train() reads agent.pt +
            # train_state.pt and continues the episode numbering); else
            # start from scratch
            resume = os.path.exists(os.path.join(run_dir, "train_state.pt"))
            t0 = time.time()
            train(cfg, resume=resume)
            s = evaluate(cfg)
            e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
            rec = {
                "key": key, "cell": label, "reward_mode": mode,
                "aging_mode": aging, "seed": seed,
                "episodes": cfg.episodes,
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
                "local_queue_slopes_per_device": s.get(
                    "local_queue_slopes_per_device"),
                "burn_stable": s.get("burn_stable"),
                "non_stationary": s.get("non_stationary"),
                "total_burn_slots": s.get("total_burn_slots"),
                "approach_met": bool(e1 >= 0.35 and e2 >= 0.50),
                "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                            and e2 >= cfg.eta_min[1]),
                "eta_margin": [e1 - cfg.eta_min[0], e2 - cfg.eta_min[1]],
                "cfg_signature": sig,
                "wall_minutes": round((time.time() - t0) / 60.0, 1),
            }
            records[key] = rec
            atomic_write(args.out, list(records.values()))
            print(f"[phase2-v2] done {key}: viol={rec['violation']:.4f} "
                  f"eta=[{e1:.4f},{e2:.4f}] strict="
                  f"{rec['strict_contract_met']} "
                  f"contract_stat={rec['contract_stationary']} "
                  f"({rec['wall_minutes']} min)", flush=True)

    print(f"[phase2-v2] complete: {len(records)} records -> {args.out}")


if __name__ == "__main__":
    main()
