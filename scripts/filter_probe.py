"""Short screening probe for the penalty-free contract-debt filter."""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.config import Params
from src.contract_debt_filter import ContractDebtFilter
from src.env import QoSOffloadEnv
from src.eval_metrics import CONTRACTS, contract_metrics
from src.ppo import PPOAgent
from src.runner import _slope_per_slot


def run_mode(cfg, weights, mode, slots, stream_seed, filter_kwargs):
    torch.manual_seed(stream_seed)
    env = QoSOffloadEnv(cfg)
    env.rng = np.random.default_rng(stream_seed)
    env.reset()
    agent = PPOAgent(cfg)
    agent.load(weights)
    controller = (ContractDebtFilter(env, agent, seed=stream_seed + 70000,
                                     **filter_kwargs)
                  if mode == "filter" else None)
    logs, z_trace, y_trace = [], [], []
    started = time.time()
    for _ in range(slots):
        action = (controller.act() if controller is not None
                  else agent.act(env.current_obs(), deterministic=True)[0])
        _, _, _, info = env.step(action)
        logs.append(info)
        z_trace.append(env.Z.copy())
        y_trace.append(env.Y.copy())
    metrics = env.episode_metrics(logs)
    window = min(500, slots)
    z_arr, y_arr = np.asarray(z_trace[-window:]), np.asarray(y_trace[-window:])
    z_slopes = [_slope_per_slot(z_arr[:, p]) for p in range(env.n_prot)]
    y_slopes = [_slope_per_slot(y_arr[:, p]) for p in range(env.n_prot)]
    stationary = max(max(abs(x) for x in z_slopes),
                     max(abs(x) for x in y_slopes)) <= 1e-3
    compliance = contract_metrics(
        metrics["tier_completion"], metrics["tier_norm_delay"],
        cfg.eta_min, cfg.t_max, stationary)
    result = {
        "mode": mode,
        "slots": slots,
        "stream_seed": stream_seed,
        "cost": metrics["cost"],
        "violation": metrics["violation"],
        "tier_completion": metrics["tier_completion"].tolist(),
        "tier_norm_delay": metrics["tier_norm_delay"].tolist(),
        "Z_final": env.Z.tolist(),
        "Y_final": env.Y.tolist(),
        "price_z_slopes": z_slopes,
        "price_y_slopes": y_slopes,
        "wall_seconds": time.time() - started,
        **compliance,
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
    ap.add_argument("--contract", choices=sorted(CONTRACTS), default="K0_base")
    ap.add_argument("--slots", type=int, default=1000)
    ap.add_argument("--stream_seed", type=int, default=2345)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--scenarios", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--out", default="results/filter_probe/probe.json")
    args = ap.parse_args()

    cfg = Params.load(os.path.join(args.weights_dir, "config.json"))
    spec = CONTRACTS[args.contract]
    cfg.eta_min = list(spec["eta_min"])
    cfg.t_max = list(spec["t_max"])
    cfg = cfg.finalize()
    weights = os.path.join(args.weights_dir, "agent.pt")
    kwargs = {
        "horizon": args.horizon,
        "scenarios": args.scenarios,
        "candidate_count": args.candidates,
    }
    rows = [
        run_mode(cfg, weights, "base", args.slots, args.stream_seed, kwargs),
        run_mode(cfg, weights, "filter", args.slots, args.stream_seed, kwargs),
    ]
    atomic_json(args.out, rows)
    base, filtered = rows
    print(f"base   cost={base['cost']:.3f} viol={base['violation']:.3f} "
          f"eta={np.round(base['tier_completion'][:2], 3).tolist()}")
    fs = filtered["filter"]
    print(f"filter cost={filtered['cost']:.3f} viol={filtered['violation']:.3f} "
          f"eta={np.round(filtered['tier_completion'][:2], 3).tolist()} "
          f"fallback={fs['fallback_rate']:.3f} "
          f"p95={fs['solve_time_p95_ms']:.1f}ms")


if __name__ == "__main__":
    main()
