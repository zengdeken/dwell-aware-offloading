"""Measure H-step snapshot rollout cost with CRN scenarios."""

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
from src.eval_metrics import CONTRACTS


def candidate_actions(base, cfg, task_tiers, count):
    """Symmetric effort/cost perturbations around one valid env action."""
    base = np.asarray(base, dtype=float).reshape(cfg.devices,
                                                  cfg.tasks_per_slot + 1)
    candidates = [base.copy()]
    scales = [0.5, 0.75, 1.25, 1.5]
    for scale in scales:
        a = base.copy()
        a[:, :cfg.tasks_per_slot] = np.clip(
            a[:, :cfg.tasks_per_slot] * scale, 0.0, 1.0)
        candidates.append(a)
        a = base.copy()
        a[:, -1] = np.clip(a[:, -1] * scale, 0.0, 1.0)
        candidates.append(a)
    for tier in range(cfg.protected_low):
        for delta in (-0.25, 0.25):
            a = base.copy()
            mask = (task_tiers == tier)
            a[:, :cfg.tasks_per_slot][mask] = np.clip(
                a[:, :cfg.tasks_per_slot][mask] + delta, 0.0, 1.0)
            candidates.append(a)
    candidates.extend([
        np.zeros_like(base),
        np.ones_like(base),
    ])
    candidates[-2][:, -1] = 0.0

    unique = []
    seen = set()
    for action in candidates:
        key = tuple(np.round(action.reshape(-1), 8))
        if key not in seen:
            seen.add(key)
            unique.append(action.reshape(-1))
    while len(unique) < count:
        rng = np.random.default_rng(9100 + len(unique))
        a = base.copy()
        a[:, :cfg.tasks_per_slot] = np.clip(
            a[:, :cfg.tasks_per_slot] + rng.uniform(-0.3, 0.3,
                                                     (cfg.devices,
                                                      cfg.tasks_per_slot)),
            0.0, 1.0)
        a[:, -1] = np.clip(a[:, -1] + rng.uniform(-0.2, 0.2, cfg.devices),
                            0.0, 1.0)
        unique.append(a.reshape(-1))
    return unique[:count]


def scenario_states(env, count, seed):
    base = env.state_dict()
    states = []
    for idx in range(count):
        env.load_state_dict(base)
        env.rng = np.random.default_rng(seed + idx)
        states.append(env.state_dict())
    env.load_state_dict(base)
    return states


def benchmark(env, candidates, horizon, scenarios, trials):
    states = scenario_states(env, scenarios, 70000)
    base_state = env.state_dict()
    durations = []
    scores = None
    for _ in range(trials):
        t0 = time.perf_counter()
        trial_scores = []
        for action in candidates:
            costs, debts = [], []
            for state in states:
                env.load_state_dict(state)
                follow = action
                cost = 0.0
                for step in range(horizon):
                    chosen = action if step == 0 else follow
                    _, _, _, info = env.step(chosen)
                    cost += info["cost"]
                costs.append(cost / horizon)
                debts.append(float(np.max(np.r_[env.Z, env.Y])))
            trial_scores.append((float(np.mean(costs)),
                                 float(np.mean(debts))))
        durations.append(time.perf_counter() - t0)
        scores = trial_scores
    env.load_state_dict(base_state)
    return {
        "candidate_count": len(candidates),
        "horizon": horizon,
        "scenarios": scenarios,
        "env_steps_per_decision": len(candidates) * horizon * scenarios,
        "time_mean_ms": float(np.mean(durations) * 1000),
        "time_p50_ms": float(np.percentile(durations, 50) * 1000),
        "time_p95_ms": float(np.percentile(durations, 95) * 1000),
        "sample_scores": scores[:3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", choices=sorted(CONTRACTS),
                    default="K0_base")
    ap.add_argument("--candidates", type=int, default=18)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--scenarios", type=int, default=8)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--out", default="results/rollout_benchmark.json")
    args = ap.parse_args()

    cfg = Params().finalize()
    spec = CONTRACTS[args.contract]
    cfg.eta_min = list(spec["eta_min"])
    cfg.t_max = list(spec["t_max"])
    cfg = cfg.finalize()
    env = QoSOffloadEnv(cfg)
    env.reset()
    warm = DPPCoordinateController(env, rounds=0)
    for _ in range(args.warmup):
        action = warm.act()
        env.step(action)

    base = warm.act()
    candidates = candidate_actions(base, cfg, env.task_tier.copy(),
                                   args.candidates)
    result = benchmark(env, candidates, args.horizon, args.scenarios,
                       args.trials)
    result["contract"] = args.contract
    result["action_layout"] = "per-device interleaved [rho..., power]"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
