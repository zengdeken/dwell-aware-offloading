"""Route-2 screening probe: non-learning DPP controller on three contracts.

Experimental plan (2026-09-29): K0 / K2 / K3 x 3 eval seeds, NO training, NO
per-contract tuning (V, lambda_phy, grids are global constants). Protocol:
Z/Y=0 cold start, per-tier/per-device steady-state burn-in (same tolerance
as the RL evaluation), logged episodes via env.episode_metrics. Also
records per-slot solve time and the empirical xi of the coordinate search.

Probe-scale protocol (documented deviation): min_burn 3000, max_burn 15000,
window 1500, 10 logged episodes x 100 slots - the full route restores the
standard budget after the gate.

Usage:
  python scripts/dpp_probe.py --contract K0_base --seed 2345
  python scripts/dpp_probe.py --shard i/N         # parallel over the 9 runs
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params
from src.dpp_controller import DPPCoordinateController
from src.env import QoSOffloadEnv
from src.eval_metrics import CONTRACTS as ALL_CONTRACTS, contract_metrics
from src.runner import _slope_per_slot, steady_enough

ROOT = "results/dpp_probe"
CONTRACTS = {
    name: ALL_CONTRACTS[name]
    for name in ("K0_base", "K2_tight_eta", "K3_tight_dly")
}
EVAL_SEEDS = [2345, 2346, 2347]

MIN_BURN = 3000
MAX_BURN = 15000
WINDOW = 1500
LOG_EPISODES = 10
SLOTS = 100


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def run_one(cname, seed):
    key = f"dpp_{cname}_s{seed}"
    out_path = os.path.join(ROOT, f"{key}.json")
    if os.path.exists(out_path):
        print(f"[probe] skip {key} (done)")
        return
    c = CONTRACTS[cname]
    cfg = Params().finalize()
    cfg.eta_min = c["eta_min"]
    cfg.t_max = c["t_max"]
    cfg.reward_mode = "vq"          # G objective (prices + physical drift)
    cfg.aging_mode = "none"         # pure controller: ordering is fixed
    cfg.time_slots = SLOTS
    cfg.eval_seed = seed
    cfg = cfg.finalize()

    env = QoSOffloadEnv(cfg)
    env.rng = np.random.default_rng(seed)   # eval seed drives the stream
    env.reset()
    ctrl = DPPCoordinateController(env, rounds=2)

    t_start = time.time()
    # ---- cold-start segment (first 2000 slots logged separately) ----
    cold_logs = []
    for _ in range(2000):
        a = ctrl.act()
        _, _, _, info = env.step(a)
        cold_logs.append(info)

    # ---- steady-state burn-in (per-tier / per-device slopes) ----
    z_traj, y_traj, lq_traj, eh, el = [], [], [], [], []
    burn = 0
    stable = False
    check = max(1, WINDOW // 5)
    while burn < MAX_BURN:
        a = ctrl.act()
        env.step(a)
        burn += 1
        z_traj.append(env.Z.copy())
        y_traj.append(env.Y.copy())
        lq_traj.append((env.local_q / env.cap_loc).copy())
        eh.append(env.Qe_high / env.cap_high)
        el.append(env.Qe_low / env.cap_low)
        if burn >= MIN_BURN and burn % check == 0:
            w = WINDOW
            za, ya, la = np.array(z_traj[-w:]), np.array(y_traj[-w:]), np.array(lq_traj[-w:])
            stable = steady_enough(
                [_slope_per_slot(za[:, p]) for p in range(env.n_prot)],
                [_slope_per_slot(ya[:, p]) for p in range(env.n_prot)],
                [_slope_per_slot(la[:, i]) for i in range(env.M)],
                [_slope_per_slot(eh[-w:])], [_slope_per_slot(el[-w:])])
            if stable:
                break
    w = min(WINDOW, max(1, burn))
    za, ya, la = np.array(z_traj[-w:]), np.array(y_traj[-w:]), np.array(lq_traj[-w:])
    z_sl = [_slope_per_slot(za[:, p]) for p in range(env.n_prot)]
    y_sl = [_slope_per_slot(ya[:, p]) for p in range(env.n_prot)]
    lq_sl = [_slope_per_slot(la[:, i]) for i in range(env.M)]
    eh_sl, el_sl = _slope_per_slot(eh[-w:]), _slope_per_slot(el[-w:])
    phys_stat = max(max(abs(x) for x in lq_sl), abs(eh_sl),
                    abs(el_sl)) <= 1e-4
    price_stat = max(max(abs(x) for x in z_sl),
                     max(abs(x) for x in y_sl)) <= 1e-3

    # ---- logged steady-state episodes ----
    logs = []
    for ep in range(LOG_EPISODES):
        env.rng = np.random.default_rng(seed * 100000 + ep)
        for _ in range(SLOTS):
            a = ctrl.act()
            _, _, _, info = env.step(a)
            logs.append(info)
    m = env.episode_metrics(logs)
    cold = env.episode_metrics(cold_logs)
    e1, e2 = m["tier_completion"][0], m["tier_completion"][1]
    compliance = contract_metrics(
        m["tier_completion"], m["tier_norm_delay"],
        cfg.eta_min, cfg.t_max, bool(phys_stat and price_stat))
    st = np.array(ctrl.solve_times)
    rec = {
        "key": key, "contract": cname, "seed": seed,
        "violation": m["violation"], "cost": m["cost"],
        "tier_completion": m["tier_completion"].tolist(),
        "tier_norm_delay": m["tier_norm_delay"].tolist(),
        "tier_p95_norm_delay": m["tier_p95_norm_delay"].tolist(),
        "tier_starvation_rate": m["tier_starvation_rate"].tolist(),
        "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                    and e2 >= cfg.eta_min[1]),
        **compliance,
        "physical_stationary": bool(phys_stat),
        "price_stationary": bool(price_stat),
        "contract_stationary": bool(phys_stat and price_stat),
        "price_z_slopes_per_tier": [float(x) for x in z_sl],
        "price_y_slopes_per_tier": [float(x) for x in y_sl],
        "cold_start_violation": cold["violation"],
        "total_burn_slots": 2000 + burn,
        "burn_stable": bool(stable),
        "solve_time_mean_ms": float(st.mean() * 1000),
        "solve_time_p95_ms": float(np.percentile(st, 95) * 1000),
        "xi_proxy_mean": ctrl.xi_proxy(),
        "wall_minutes": round((time.time() - t_start) / 60, 1),
    }
    atomic_write(out_path, rec)
    print(f"[probe] done {key}: viol={rec['violation']:.4f} "
          f"full={rec['valid_full_contract_met']} "
          f"stat={rec['contract_stationary']} "
          f"solve={rec['solve_time_mean_ms']:.0f}ms "
          f"({rec['wall_minutes']}min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--shard", type=str, default=None)
    args = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)

    jobs = [(c, s) for c in CONTRACTS for s in EVAL_SEEDS]
    if args.contract and args.seed:
        jobs = [(args.contract, args.seed)]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        jobs = [j for idx, j in enumerate(jobs) if idx % n == i]
    for c, s in jobs:
        run_one(c, s)


if __name__ == "__main__":
    main()
