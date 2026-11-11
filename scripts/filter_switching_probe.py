"""Core rapid-contract-switching experiment for the debt filter."""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import Params
from src.contract_debt_filter import ContractDebtFilter
from src.env import QoSOffloadEnv
from src.eval_metrics import CONTRACTS, contract_metrics
from src.ppo import PPOAgent
from src.runner import _slope_per_slot


CONTRACT_NAMES = ["K0_base", "K1_loose_eta", "K2_tight_eta",
                  "K3_tight_dly"]


def cycle_order(cycle, seed):
    rng = np.random.default_rng(seed * 1000003 + cycle)
    return list(rng.permutation(CONTRACT_NAMES))


def switch_contract(env, current, target, bank):
    if current is not None:
        bank[current] = {
            "Z": env.Z.copy(),
            "Y": env.Y.copy(),
        }
    spec = CONTRACTS[target]
    env.set_contract(spec["eta_min"], spec["t_max"])
    state = bank.get(target)
    if state is None:
        env.Z[:] = 0.0
        env.Y[:] = 0.0
    else:
        env.Z[:] = state["Z"]
        env.Y[:] = state["Y"]
    env.last_gz[:] = 0.0
    env.last_gy[:] = 0.0
    env.last_present[:] = False


def run_switching(cfg, weights, mode, stream_seed, dwell_slots,
                  warmup_cycles, eval_cycles, filter_kwargs):
    torch.manual_seed(stream_seed)
    env = QoSOffloadEnv(cfg)
    env.rng = np.random.default_rng(stream_seed)
    env.reset()
    agent = PPOAgent(cfg)
    agent.load(weights)
    controller = (ContractDebtFilter(env, agent, seed=stream_seed + 90000,
                                     **filter_kwargs)
                  if mode == "filter" else None)

    bank = {}
    active = None
    logs = defaultdict(list)
    z_trace = defaultdict(list)
    y_trace = defaultdict(list)
    physical = []
    started = time.time()
    total_cycles = warmup_cycles + eval_cycles

    for cycle in range(total_cycles):
        recording = cycle >= warmup_cycles
        for cname in cycle_order(cycle, stream_seed):
            switch_contract(env, active, cname, bank)
            active = cname
            for _ in range(dwell_slots):
                action = (controller.act() if controller is not None
                          else agent.act(env.current_obs(),
                                         deterministic=True)[0])
                _, _, _, info = env.step(action)
                if recording:
                    logs[cname].append(info)
                    z_trace[cname].append(env.Z.copy())
                    y_trace[cname].append(env.Y.copy())
                    physical.append([
                        info["local_queue_norm"],
                        info["edge_high_queue_norm"],
                        info["edge_low_queue_norm"],
                    ])
    switch_contract(env, active, active, bank)

    window = min(2000, len(physical))
    phy = np.asarray(physical[-window:], dtype=float)
    physical_slopes = [_slope_per_slot(phy[:, i]) for i in range(3)]
    physical_stationary = max(abs(x) for x in physical_slopes) <= 1e-4

    rows = []
    for cname in CONTRACT_NAMES:
        metrics = env.episode_metrics(logs[cname])
        z = np.asarray(z_trace[cname], dtype=float)
        y = np.asarray(y_trace[cname], dtype=float)
        w = min(500, len(z))
        z_slopes = [_slope_per_slot(z[-w:, p]) for p in range(env.n_prot)]
        y_slopes = [_slope_per_slot(y[-w:, p]) for p in range(env.n_prot)]
        price_stationary = max(
            max(abs(x) for x in z_slopes),
            max(abs(x) for x in y_slopes)) <= 1e-3
        stationary = physical_stationary and price_stationary
        spec = CONTRACTS[cname]
        compliance = contract_metrics(
            metrics["tier_completion"], metrics["tier_norm_delay"],
            spec["eta_min"], spec["t_max"], stationary)
        rows.append({
            "contract": cname,
            "slots": len(logs[cname]),
            "cost": metrics["cost"],
            "violation": metrics["violation"],
            "tier_completion": metrics["tier_completion"].tolist(),
            "tier_norm_delay": metrics["tier_norm_delay"].tolist(),
            "physical_stationary": physical_stationary,
            "price_stationary": price_stationary,
            "contract_stationary": stationary,
            "physical_slopes": physical_slopes,
            "price_z_slopes": z_slopes,
            "price_y_slopes": y_slopes,
            "Z_final": z[-1].tolist(),
            "Y_final": y[-1].tolist(),
            **compliance,
        })
    result = {
        "mode": mode,
        "stream_seed": stream_seed,
        "dwell_slots": dwell_slots,
        "warmup_cycles": warmup_cycles,
        "eval_cycles": eval_cycles,
        "wall_seconds": time.time() - started,
        "valid_count": sum(r["valid_full_contract_met"] for r in rows),
        "stationary_count": sum(r["contract_stationary"] for r in rows),
        "cost_mean": float(np.mean([r["cost"] for r in rows])),
        "violation_mean": float(np.mean([r["violation"] for r in rows])),
        "contracts": rows,
    }
    if controller is not None:
        result["filter"] = controller.summary()
    return result


def atomic_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--stream_seed", type=int, default=2345)
    ap.add_argument("--dwell_slots", type=int, default=100)
    ap.add_argument("--warmup_cycles", type=int, default=5)
    ap.add_argument("--eval_cycles", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--scenarios", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--out", default="results/filter_switching/probe.json")
    args = ap.parse_args()

    cfg = Params.load(os.path.join(args.weights_dir, "config.json"))
    cfg = cfg.finalize()
    weights = os.path.join(args.weights_dir, "agent.pt")
    kwargs = {"horizon": args.horizon, "scenarios": args.scenarios,
              "candidate_count": args.candidates}
    rows = [
        run_switching(cfg, weights, "base", args.stream_seed,
                      args.dwell_slots, args.warmup_cycles,
                      args.eval_cycles, kwargs),
        run_switching(cfg, weights, "filter", args.stream_seed,
                      args.dwell_slots, args.warmup_cycles,
                      args.eval_cycles, kwargs),
    ]
    atomic_json(args.out, rows)
    for row in rows:
        extra = row.get("filter", {})
        print(f"{row['mode']:<6} valid={row['valid_count']}/4 "
              f"stationary={row['stationary_count']}/4 "
              f"cost={row['cost_mean']:.3f} "
              f"viol={row['violation_mean']:.3f} "
              f"p95={extra.get('solve_time_p95_ms', 0.0):.1f}ms")


if __name__ == "__main__":
    main()
