"""E7 pilot: 5 reward x aging cells x 3 training seeds x
600 episodes, paired comparison on shared training/eval seeds.

Cells (identical env, physics, cost; ONLY the tier-price mechanism varies;
the physical-drift stability term is shared reward foundation in all cells):
  A  vq reward      + price-driven aging   (full method)
  B  fixed penalty  + constant aging       (classical baseline)
  C  vq reward      + constant aging       (price only)
  D  fixed penalty  + vq-driven aging      (aging only)
  E  none reward    + no aging             (pure efficiency floor)

Per (cell, seed): train 600 episodes, then evaluate with the MAIN
stochastic policy mode at the steady-state burn-in. Results are appended
incrementally to results/e7_pilot/pilot.json so the pilot survives
interruption; existing (cell, seed) pairs are skipped on re-run.

Usage:
  python scripts/e7_pilot.py --episodes 600 --seeds 1234 2234 3234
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

APPROACH_GATE = (0.35, 0.50)   # E7 start gate (not the formal contract)


def cfg_signature(cfg):
    """Hash of the experiment-relevant config (excludes run/output naming)
    so records are never wrongly skipped after a config change."""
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
    blob = json.dumps(d, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def eval_metadata(cfg, s):
    """Contract-wording fields + the config signature."""
    e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
    approach_met = bool(e1 >= APPROACH_GATE[0] and e2 >= APPROACH_GATE[1])
    strict = bool(e1 >= cfg.eta_min[0] and e2 >= cfg.eta_min[1])
    return {
        "approach_met": approach_met,
        "strict_contract_met": strict,
        "eta_margin": [e1 - cfg.eta_min[0], e2 - cfg.eta_min[1]],
        "cfg_signature": cfg_signature(cfg),
    }


E7_GRID = [
    ("A_vq_agingvq", "vq", "vq"),
    ("B_fixed_agingconst", "fixed", "constant"),
    ("C_vq_agingconst", "vq", "constant"),
    ("D_fixed_agingvq", "fixed", "vq"),
    ("E_none_agingnone", "none", "none"),
]


def _atomic_write_json(path, data):
    """Temp file + os.replace: an interrupt can never corrupt pilot.json."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--time_slots", type=int, default=100)
    ap.add_argument("--seeds", type=str, default="1234 2234 3234")
    ap.add_argument("--out", type=str, default="results/e7_pilot/pilot.json")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split()]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    records = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            records = {r["key"]: r for r in json.load(f)}
    print(f"[pilot] {len(seeds)} seeds x {len(E7_GRID)} cells x "
          f"{args.episodes} episodes; {len(records)} records already done",
          flush=True)

    for seed in seeds:
        for label, mode, aging in E7_GRID:
            key = f"{label}_s{seed}"
            sig = cfg_signature(cfg)
            if key in records:
                if records[key].get("cfg_signature") == sig:
                    print(f"[pilot] skip {key} (done, signature match)", flush=True)
                    continue
                print(f"[pilot] {key} exists with a different config "
                      f"signature - re-running and overwriting", flush=True)
            cfg = Params().finalize()
            cfg.reward_mode = mode
            cfg.aging_mode = aging
            cfg.episodes = args.episodes
            cfg.time_slots = args.time_slots
            cfg.seed = seed
            cfg.run_name = f"e7p_{label}_s{seed}"
            t0 = time.time()
            train(cfg)
            s = evaluate(cfg)   # stochastic main mode, steady-state burn-in
            rec = {
                "key": key, "cell": label, "reward_mode": mode,
                "aging_mode": aging, "seed": seed,
                "episodes": args.episodes,
                "cost": s["cost"], "violation": s["violation"],
                "tier_completion": s["tier_completion"],
                "tier_norm_delay": s["tier_norm_delay"],
                "tier_p95_norm_delay": s["tier_p95_norm_delay"],
                "tier_starvation_rate": s["tier_starvation_rate"],
                "tier_utility": s["tier_utility"],
                "gate_rate": s.get("offload_gate_rate"),
                "conditional_rho_mean": s.get("conditional_rho_mean"),
                "all_local_device_rate": s.get("all_local_device_rate"),
                "burn_stable": s.get("burn_stable"),
                "total_burn_slots": s.get("total_burn_slots"),
                "non_stationary": s.get("non_stationary"),
                # physics-infeasible marking: a cell whose
                # burn-in never stabilizes is NOT a giant-mean data point -
                # it is flagged and excluded from naive significance tests
                "physics_non_stationary": bool(s.get("non_stationary")),
                "policy_infeasible": bool(s.get("non_stationary")),
                **eval_metadata(cfg, s),
                "wall_minutes": round((time.time() - t0) / 60.0, 1),
            }
            records[key] = rec
            _atomic_write_json(args.out, list(records.values()))
            print(f"[pilot] done {key}: viol={rec['violation']:.3f} "
                  f"eta={np_round(rec['tier_completion'])} "
                  f"({rec['wall_minutes']} min)", flush=True)

    # paired per-seed deltas vs the classical baseline (cell B)
    print("\n[pilot] paired deltas (A - B, per seed):")
    for seed in seeds:
        ka, kb = f"A_vq_agingvq_s{seed}", f"B_fixed_agingconst_s{seed}"
        if ka in records and kb in records:
            ra, rb = records[ka], records[kb]
            print(f"  seed {seed}: dviol={ra['violation'] - rb['violation']:+.3f} "
                  f"dstarv1={ra['tier_starvation_rate'][0] - rb['tier_starvation_rate'][0]:+.3f} "
                  f"dp95_1={ra['tier_p95_norm_delay'][0] - rb['tier_p95_norm_delay'][0]:+.2f}")


def np_round(lst):
    import numpy as np
    return np.round(lst, 3).tolist()


if __name__ == "__main__":
    main()
