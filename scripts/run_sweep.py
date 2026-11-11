"""Parameter sweeps for the paper: V sweep (fairness-efficiency trade-off),
tier-mix sweep (robustness, zero-shot), eps sweep (price responsiveness).

Examples:
  python scripts/run_sweep.py --sweep V --episodes 800
  python scripts/run_sweep.py --sweep mix --run_name vq_default --zero_shot
  python scripts/run_sweep.py --sweep eps --episodes 800
"""

import copy
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import evaluate, train


def _cfg_for(mode, run_name, episodes, time_slots):
    c = Params().finalize()
    c.reward_mode = mode
    c.policy = "ppo"
    c.run_name = run_name
    c.episodes = episodes
    c.time_slots = time_slots
    return c


def _flat_metrics(summary):
    row = {
        "run_name": summary["run_name"],
        "reward_mode": summary["reward_mode"],
        "aging_mode": summary.get("aging_mode", "n/a"),
        "cost": summary["cost"],
        "violation": summary["violation"],
    }
    for i, (comp, starv) in enumerate(zip(summary["tier_completion"],
                                          summary["tier_starvation_rate"]), start=1):
        row[f"tier{i}_completion"] = comp
        row[f"tier{i}_starvation"] = starv
    for i, d in enumerate(summary["tier_norm_delay"], start=1):
        row[f"tier{i}_norm_delay"] = d
    for i, u in enumerate(summary.get("tier_utility", []), start=1):
        row[f"tier{i}_utility"] = u
    for i, q in enumerate(summary.get("tier_p95_norm_delay", []), start=1):
        row[f"tier{i}_p95_norm_delay"] = q
    return row


def _append_csv(rows, path):
    if not rows:
        return
    fields = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("saved:", path)


def sweep_v(episodes, time_slots, seed_base=1234):
    """Fairness-efficiency trade-off. aging_mode is held at "constant" for
    both cells so the V-response isolates the virtual-queue PRICE dynamics
    (the aging mechanism is E7's business); the doc's E2 expectation
    ("vq responds, fixed flat") is read against this CSV."""
    rows = []
    for V in [1.0, 5.0, 20.0, 100.0]:
        name = f"sweepV_v{V:g}"
        cfg = _cfg_for("vq", name, episodes, time_slots)
        cfg.V = V
        cfg.aging_mode = "constant"
        cfg.seed = seed_base
        train(cfg)
        s = evaluate(cfg)
        rows.append({"V": V, **_flat_metrics(s)})
    _append_csv(rows, os.path.join("results", "sweep_V.csv"))


def sweep_mix(run_name, zero_shot=True, episodes=800, time_slots=200, seed_base=1234):
    """High-tier proportion sweep. tier_probs over 3 tiers: (1-h)/2, (1-h)/2, h."""
    rows = []
    src_cfg_path = os.path.join("results", run_name, "config.json")
    src_weights = os.path.join("results", run_name, "agent.pt")
    for h in [0.1, 0.2, 0.3, 0.4, 0.5]:
        probs = [(1 - h) / 2, (1 - h) / 2, h]
        name = f"sweepMix_h{h:g}"
        if zero_shot:
            cfg = Params.load(src_cfg_path)
            cfg.run_name = name
            cfg.tier_probs = probs
            cfg.eval_seed = 2345
            s = evaluate(cfg, weights_from=src_weights)
        else:
            cfg = _cfg_for("vq", name, episodes, time_slots)
            cfg.tier_probs = probs
            cfg.seed = seed_base
            train(cfg)
            s = evaluate(cfg)
        rows.append({"high_ratio": h, **_flat_metrics(s)})
    _append_csv(rows, os.path.join("results", "sweep_mix.csv"))


def sweep_eps(episodes, time_slots, seed_base=1234):
    """Price-response sweep: fixed-gain curves + one adaptive-gain curve
    (v2.0 section 8.2). The adaptive cell starts at the middle fixed value
    and must track or beat the fixed-envelope per E4's acceptance line."""
    rows = []
    for eps in [0.02, 0.05, 0.1, 0.2]:
        name = f"sweepEps_{eps:g}"
        cfg = _cfg_for("vq", name, episodes, time_slots)
        cfg.eps_z = eps
        cfg.eps_y = eps
        cfg.seed = seed_base
        train(cfg)
        s = evaluate(cfg)
        rows.append({"eps": eps, **_flat_metrics(s)})
    name = "sweepEps_adaptive"
    cfg = _cfg_for("vq", name, episodes, time_slots)
    cfg.eps_mode = "adaptive"
    cfg.eps_z = 0.05   # starting point, adapts from here
    cfg.eps_y = 0.05
    cfg.seed = seed_base
    train(cfg)
    s = evaluate(cfg)
    rows.append({"eps": "adaptive", **_flat_metrics(s)})
    _append_csv(rows, os.path.join("results", "sweep_eps.csv"))


def sweep_e8(run_name, episodes, time_slots, seeds,
             eta_points=(0.55, 0.65, 0.75), lambdas=(1.0, 5.0, 20.0)):
    """Contract zero-shot transfer (v2.0 section 8.3).

    The vq-trained policy of `run_name` is evaluated zero-shot at each
    eta_min point (prices are the contract interface: new contract = new
    price interpretation, same weights). The fixed-penalty baseline is
    RETRAINED per (eta point, lambda_f) cell with the best cell per point
    reported - that is the tuned competition the zero-shot claim must beat.
    t_max is held at the trained values; only the completion floor moves.
    """
    src_cfg_path = os.path.join("results", run_name, "config.json")
    src_weights = os.path.join("results", run_name, "agent.pt")
    rows = []
    seed = seeds[0] if seeds else 1234
    for eta in eta_points:
        # (a) zero-shot vq transfer
        cfg = Params.load(src_cfg_path)
        cfg.run_name = f"e8_vq_zs_eta{eta:g}"
        cfg.eta_min = [eta] * cfg.protected_low
        cfg.eval_seed = 2345
        s = evaluate(cfg, weights_from=src_weights)
        rows.append({"eta_min_floor": eta, "family": "vq_zero_shot",
                     "param": "n/a", "seed": "zs", **_flat_metrics(s)})
        # (b) fixed-penalty baseline re-tuned per point
        best = None
        for lam in lambdas:
            name = f"e8_fixed_eta{eta:g}_lam{lam:g}"
            fcfg = _cfg_for("fixed", name, episodes, time_slots)
            fcfg.eta_min = [eta] * fcfg.protected_low
            fcfg.fixed_penalty = lam
            fcfg.seed = seed
            train(fcfg)
            fs = evaluate(fcfg)
            rows.append({"eta_min_floor": eta, "family": "fixed_retuned",
                         "param": lam, "seed": seed, **_flat_metrics(fs)})
            key = (fs["violation"], fs["tier_starvation_rate"][:cfg.protected_low])
            if best is None or key < best[0]:
                best = (key, lam, fs)
        if best:
            rows.append({"eta_min_floor": eta, "family": "fixed_best",
                         "param": best[1], "seed": seed, **_flat_metrics(best[2])})
    _append_csv(rows, os.path.join("results", "sweep_e8.csv"))


# E7 cross ablation: reward mode x aging mechanism (v1.1 doc section 5.2).
# A = full method; B = classical fixed-penalty + static aging; C isolates the
# price contribution (A vs C); D isolates the aging contribution (A vs D);
# E is the pure-efficiency floor. Z/Y evolve identically under every reward
# mode, so price-driven aging under "fixed" (cell D) uses the same formula.
E7_GRID = [
    ("A_vq_agingvq", "vq", "vq"),
    ("B_fixed_agingconst", "fixed", "constant"),
    ("C_vq_agingconst", "vq", "constant"),
    ("D_fixed_agingvq", "fixed", "vq"),
    ("E_none_agingnone", "none", "none"),
]


def sweep_e7(episodes, time_slots, seeds):
    rows = []
    for seed in seeds:
        for label, mode, aging in E7_GRID:
            name = f"e7_{label}_s{seed}"
            cfg = _cfg_for(mode, name, episodes, time_slots)
            cfg.aging_mode = aging
            cfg.seed = seed
            train(cfg)
            s = evaluate(cfg)
            rows.append({"cell": label, "reward_mode": mode, "aging_mode": aging,
                         "seed": seed, **_flat_metrics(s)})
    _append_csv(rows, os.path.join("results", "sweep_e7.csv"))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--sweep", choices=["V", "mix", "eps", "e7", "e8"], required=True)
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--time_slots", type=int, default=200)
    p.add_argument("--run_name", type=str, default="vq_default",
                   help="trained run to reuse for the zero-shot mix sweep")
    p.add_argument("--retrain", action="store_true",
                   help="retrain per mix point instead of zero-shot transfer")
    p.add_argument("--seeds", type=str, default="1234",
                   help="space-separated training seeds (e7 uses one run per seed)")
    a = p.parse_args()
    seeds = [int(x) for x in a.seeds.split()]
    if a.sweep == "V":
        sweep_v(a.episodes, a.time_slots)
    elif a.sweep == "mix":
        sweep_mix(a.run_name, zero_shot=not a.retrain, episodes=a.episodes,
                  time_slots=a.time_slots)
    elif a.sweep == "eps":
        sweep_eps(a.episodes, a.time_slots)
    elif a.sweep == "e8":
        sweep_e8(a.run_name, a.episodes, a.time_slots, seeds)
    else:
        sweep_e7(a.episodes, a.time_slots, seeds)
