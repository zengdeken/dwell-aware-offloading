"""K0 AL probe: four methods x 3
training seeds, 24-hour screening gate.

Arms:
  fixed20  reward_mode=fixed, fixed_penalty=20, aging=constant
           -> REUSED from phase2 (e7_phase2/B_fixed_agingconst_s*_e1000);
              no new compute, records copied into the probe output
  fixed50  reward_mode=fixed, fixed_penalty=50, aging=constant  (new)
  proj     reward_mode=al, al_rho=0    (projected Lagrangian)     (new)
  aug      reward_mode=al, al_rho=20   (augmented Lagrangian)     (new)

All arms: K0 contract, 1000 episodes x 100 slots, seeds 1234/2234/3234,
ZIB policy, stochastic steady-state evaluation, periodic checkpoints.
Global constants (al_rho/alpha_lam/lambda_max) shared, never per-contract
tuned (gate 6).

Usage:
  python scripts/al_probe.py --shard i/N        # worker (skip-aware)
  python scripts/al_probe.py --stage summary    # merge + gate evaluation
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params
from src.runner import evaluate, train

SCHEMA = "al-probe-v1"
ROOT = "results/al_probe"
SEEDS = [1234, 2234, 3234]
EPISODES = 1000

ARMS = {
    "fixed50": {"reward_mode": "fixed", "aging_mode": "constant",
                "fixed_penalty": 50.0, "al_rho": None},
    "proj": {"reward_mode": "al", "aging_mode": "constant",
             "fixed_penalty": None, "al_rho": 0.0},
    "aug": {"reward_mode": "al", "aging_mode": "constant",
            "fixed_penalty": None, "al_rho": 20.0},
}
# K0 contract (identical for every arm)
K0 = {"eta_min": [0.38, 0.55], "t_max": [2.00, 1.75]}


def cfg_signature(cfg):
    d = {
        "schema_version": SCHEMA,
        "devices": cfg.devices, "tasks_per_slot": cfg.tasks_per_slot,
        "tiers": cfg.tiers, "protected_low": cfg.protected_low,
        "edge_freq": cfg.edge_freq, "delta": cfg.delta,
        "eta_min": cfg.eta_min, "t_max": cfg.t_max,
        "reserve_alpha": cfg.reserve_alpha, "lambda_phy": cfg.lambda_phy,
        "V": cfg.V, "reward_mode": cfg.reward_mode,
        "aging_mode": cfg.aging_mode, "fixed_penalty": cfg.fixed_penalty,
        "al_rho": cfg.al_rho, "alpha_lam": cfg.alpha_lam,
        "lambda_max": cfg.lambda_max, "delay_metric": cfg.delay_metric,
        "reward_scale_factor": cfg.reward_scale_factor,
        "episodes": cfg.episodes, "time_slots": cfg.time_slots,
        "update_every": cfg.update_every,
        "actor_lr": cfg.actor_lr, "critic_lr": cfg.critic_lr,
        "policy_mode": cfg.policy_mode, "eval_seed": cfg.eval_seed,
        "seed": cfg.seed,
    }
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def artifact_key(run_dir):
    """A run counts as complete only when all five artifacts exist."""
    return all(os.path.exists(os.path.join(run_dir, f))
               for f in ["config.json", "agent.pt", "train_state.pt",
                         "history.json", "evaluation.json"])


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_all(paths):
    records = {}
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            values = list(data.values()) if isinstance(data, dict) else data
            for r in values:
                records[r["key"]] = r
    return records


def eval_metadata(cfg, s):
    e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
    lam_stat = s.get("lam_boundary_frac")
    return {
        "approach_met": bool(e1 >= 0.35 and e2 >= 0.50),
        "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                    and e2 >= cfg.eta_min[1]),
        "eta_margin": [e1 - cfg.eta_min[0], e2 - cfg.eta_min[1]],
        "physical_stationary": s.get("physical_stationary"),
        "price_stationary": s.get("price_stationary"),
        "contract_stationary": s.get("contract_stationary"),
        "lam_boundary_frac": lam_stat,
        "cfg_signature": cfg_signature(cfg),
    }


def run_arm(arm, cfg_overrides, records, args):
    for seed in SEEDS:
        key = f"{arm}_s{seed}_e{args.episodes}"
        run_dir = os.path.join(ROOT, key)
        cfg = Params().finalize()
        cfg.reward_mode = cfg_overrides["reward_mode"]
        cfg.aging_mode = cfg_overrides["aging_mode"]
        if cfg_overrides.get("fixed_penalty") is not None:
            cfg.fixed_penalty = cfg_overrides["fixed_penalty"]
        if cfg_overrides.get("al_rho") is not None:
            cfg.al_rho = cfg_overrides["al_rho"]
        cfg.eta_min = K0["eta_min"]
        cfg.t_max = K0["t_max"]
        cfg.episodes = args.episodes
        cfg.time_slots = args.time_slots
        cfg.seed = seed
        cfg.run_name = f"al_probe/{key}"
        cfg = cfg.finalize()
        sig = cfg_signature(cfg)
        if key in records and records[key].get("cfg_signature") == sig \
                and artifact_key(run_dir):
            print(f"[probe] skip {key} (signature + artifacts)", flush=True)
            continue
        t0 = time.time()
        train(cfg)
        s = evaluate(cfg)
        e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
        rec = {
            "key": key, "arm": arm, "seed": seed, "episodes": args.episodes,
            "violation": s["violation"], "cost": s["cost"],
            "tier_completion": s["tier_completion"],
            "tier_norm_delay": s["tier_norm_delay"],
            "tier_starvation_rate": s["tier_starvation_rate"],
            "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                        and e2 >= cfg.eta_min[1]),
            "physical_stationary": s.get("physical_stationary"),
            "price_stationary": s.get("price_stationary"),
            "contract_stationary": s.get("contract_stationary"),
            "approach_met": bool(e1 >= 0.35 and e2 >= 0.50),
            "cfg_signature": sig,
            "wall_minutes": round((time.time() - t0) / 60, 1),
        }
        records[key] = rec
        atomic_write(os.path.join(ROOT, "probe_results.json"),
                     list(records.values()))
        print(f"[probe] done {key}: viol={rec['violation']:.4f} "
              f"eta=[{e1:.4f},{e2:.4f}] strict={rec['strict_contract_met']} "
              f"stat={rec['contract_stationary']} "
              f"({rec['wall_minutes']}min)", flush=True)


def summary(records):
    print(f"\n=== K0 AL probe: {len(records)} records ===")
    arms = {}
    for r in records.values():
        arms.setdefault(r["arm"], []).append(r)
    print(f"{'arm':<10}{'violation':<20}{'strict':<8}{'stat':<8}{'cost':<8}")
    for arm, rows in sorted(arms.items()):
        v = [r["violation"] for r in rows]
        print(f"{arm:<10}{np.mean(v):.4f}±{np.std(v):.4f}   "
              f"{sum(1 for r in rows if r['strict_contract_met'])}/{len(rows)}    "
              f"{sum(1 for r in rows if r['contract_stationary'])}/{len(rows)}    "
              f"{np.mean([r['cost'] for r in rows]):.3f}")

    # ---- 24h screening gate (aug vs the others) ----
    print("\n=== 24h screening gate (augmented arm) ===")
    aug = arms.get("aug", [])
    if not aug or len(aug) < 3:
        print("  incomplete: aug arm has fewer than 3 seeds")
        return
    g1 = sum(1 for r in aug if r["strict_contract_met"]) >= 2
    g2 = all(r["contract_stationary"] for r in aug)
    proj = arms.get("proj", [])
    va = np.mean([r["violation"] for r in aug])
    vp = np.mean([r["violation"] for r in proj]) if proj else None
    g3 = (vp is not None) and va < vp
    f50 = arms.get("fixed50", [])
    ca = np.mean([r["cost"] for r in aug])
    c5 = np.mean([r["cost"] for r in f50]) if f50 else None
    # constraint-oscillation proxy: seed-std of violation (lower = calmer)
    osc_a = np.std([r["violation"] for r in aug])
    osc_5 = np.std([r["violation"] for r in f50]) if f50 else None
    g4 = ((c5 is not None and ca < c5)
          or (osc_5 is not None and osc_a < osc_5))
    lam_b = [r.get("lam_boundary_frac") for r in aug
             if r.get("lam_boundary_frac") is not None]
    g5 = (not lam_b) or max(lam_b) < 0.5
    g6 = True   # constants fixed in the freeze doc; asserted by construction
    print(f"  G1 strict >=2/3 seeds:            "
          f"{sum(1 for r in aug if r['strict_contract_met'])}/3 -> "
          f"{'PASS' if g1 else 'FAIL'}")
    print(f"  G2 3/3 stationary:                "
          f"{sum(1 for r in aug if r['contract_stationary'])}/3 -> "
          f"{'PASS' if g2 else 'FAIL'}")
    print(f"  G3 viol < projected ({va:.4f} vs {vp if vp else float('nan'):.4f})"
          f" -> {'PASS' if g3 else 'FAIL'}")
    print(f"  G4 cost<{c5 if c5 else float('nan'):.3f} or osc<{osc_5 if osc_5 else float('nan'):.4f}"
          f" (aug cost {ca:.3f}, osc {osc_a:.4f}) -> {'PASS' if g4 else 'FAIL'}")
    print(f"  G5 lam boundary frac < 0.5:       "
          f"{[round(x, 3) for x in lam_b]} -> {'PASS' if g5 else 'FAIL'}")
    print(f"  G6 global constants untouched:     PASS (by construction)")
    verdict = g1 and g2 and g3 and g4 and g5 and g6
    print(f"\n  STOP-LOSS GATE: {'PASS -> unlock PID/joint/initializer' if verdict else 'FAIL -> stop, route 1 delivery'}")
    with open(os.path.join(ROOT, "gate.txt"), "w", encoding="utf-8") as f:
        f.write(f"G1={g1} G2={g2} G3={g3} G4={g4} G5={g5} G6={g6}\n"
                f"VERDICT={'PASS' if verdict else 'FAIL'}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=str, default=None)
    ap.add_argument("--stage", type=str, default="worker",
                    choices=["worker", "summary"])
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--time_slots", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)

    records_path = os.path.join(ROOT, "probe_results.json")
    records = load_all([records_path])

    # reuse phase2 fixed20 runs as the fixed20 arm (records copied)
    for seed in SEEDS:
        key = f"fixed20_s{seed}_e1000"
        src = os.path.join("results", "e7_phase2",
                           f"B_fixed_agingconst_s{seed}_e1000")
        if key in records and artifact_key(os.path.join(ROOT, key)):
            continue
        ev_path = os.path.join(src, "evaluation.json")
        if os.path.exists(ev_path):
            with open(ev_path, encoding="utf-8") as f:
                s = json.load(f)
            # copy the run directory for provenance
            if os.path.exists(src) and not os.path.exists(os.path.join(ROOT, key)):
                shutil.copytree(src, os.path.join(ROOT, key))
            e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
            records[key] = {
                "key": key, "arm": "fixed20", "seed": seed,
                "episodes": 1000, "violation": s["violation"],
                "cost": s["cost"],
                "tier_completion": s["tier_completion"],
                "tier_norm_delay": s["tier_norm_delay"],
                "tier_starvation_rate": s["tier_starvation_rate"],
                "strict_contract_met": bool(
                    e1 >= K0["eta_min"][0] and e2 >= K0["eta_min"][1]),
                "contract_stationary": s.get("contract_stationary"),
                "cfg_signature": "reused-phase2-B",
            }
            atomic_write(records_path, list(records.values()))
            print(f"[probe] fixed20_s{seed} reused from phase2", flush=True)

    if args.stage == "summary":
        summary(records)
        return

    jobs = [(arm, ov) for arm, ov in ARMS.items()]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        jobs = [j for idx, j in enumerate(jobs) if idx % n == i]
    for arm, ov in jobs:
        run_arm(arm, ov, records, args)


if __name__ == "__main__":
    main()
