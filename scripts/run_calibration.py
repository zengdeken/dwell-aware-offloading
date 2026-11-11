"""Operating-point calibration for E1 (doc section 9 / M2 step).

Scans candidate load levels (edge capacity / arrivals), runs the
non-learning reference policies through the SAME mechanism layer, and
reports per-tier natural completion, normalized delay and tail levels
together with the analytic edge-pool utilization and the T5+ negative
drift condition E[A] < mu_slot.

Usage:
  python scripts/run_calibration.py --edge_freqs 30 22 18 15 12
  python scripts/run_calibration.py --reference greedy --episodes 20

Reading the output (first-paper lesson: constraints must be feasible AND
binding; the knife-edge regime is avoided by keeping the utilization of
the *relevant* resource around 0.85-0.95, not 0.99+):
  - suggested eta_min  = 0.85 x natural eta of the reference policy
  - suggested t_max    = 1.15 x natural mean tbar of the reference policy
  - suggested alpha_e  = 1.2 x top-tier arrival share (auto rule)
The "none" 500-episode training-based calibration from the doc is the
final word; this script is the fast pre-pass.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params
from src.runner import evaluate
from src.theory import chernoff_rate


def analytic_load(cfg):
    d_lo = cfg.data_size_kb[0] * 1024 * 8 * 1e-6
    d_hi = cfg.data_size_kb[1] * 1024 * 8 * 1e-6
    c_lo = cfg.comp_dens[0] * 1e-9
    c_hi = cfg.comp_dens[1] * 1e-9
    alpha = cfg.reserve_alpha if cfg.reserve_alpha > 0 else min(
        0.5, 1.2 * cfg.tier_probs[-1] / sum(cfg.tier_probs))
    mu_slot = (1.0 - alpha) * cfg.edge_freq * cfg.delta
    gamma, diag = chernoff_rate(cfg.devices, cfg.tasks_per_slot, mu_slot,
                                d_lo, d_hi, c_lo, c_hi)
    return diag, gamma


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", type=str, default="static,greedy,edge_only")
    p.add_argument("--edge_freqs", type=str, default="30,22,18,15,12",
                   help="candidate edge capacities (Gcycles/s) to scan")
    p.add_argument("--tasks_per_slot", type=int, default=None,
                   help="alternative load knob (scanned instead of edge_freq if set)")
    p.add_argument("--episodes", type=int, default=10, help="eval episodes per point")
    p.add_argument("--seed", type=int, default=2345)
    p.add_argument("--reference", type=str, default="greedy",
                   choices=["static", "greedy", "edge_only"],
                   help="policy whose natural levels set the suggested contracts")
    args = p.parse_args()

    rows = []
    if args.tasks_per_slot:
        knobs = [("tasks_per_slot", float(k)) for k in
                 [int(x) for x in args.tasks_per_slot.split(",")]]
    else:
        knobs = [("edge_freq", float(x)) for x in args.edge_freqs.split(",")]

    for knob, value in knobs:
        for pol in args.policies.split(","):
            cfg = Params().finalize()
            cfg.policy = pol
            cfg.run_name = f"calib_{pol}_{knob}{value:g}"
            cfg.eval_episodes = args.episodes
            cfg.eval_seed = args.seed
            setattr(cfg, knob, int(value) if knob == "tasks_per_slot" else value)
            cfg = cfg.finalize()
            s = evaluate(cfg)
            diag, gamma = analytic_load(cfg)
            rows.append({
                "knob": knob, "value": value, "policy": pol,
                "edge_pool_utilization": round(diag["utilization"], 3),
                "negative_drift": diag["feasible"] and gamma is not None,
                "cost": round(s["cost"], 3),
                "violation": round(s["violation"], 4),
                "eta_t1": round(s["tier_completion"][0], 3),
                "eta_t2": round(s["tier_completion"][1], 3),
                "eta_top": round(s["tier_completion"][-1], 3),
                "tbar_t1": round(s["tier_norm_delay"][0], 3),
                "tbar_t2": round(s["tier_norm_delay"][1], 3),
                "p95_t1": round(s["tier_p95_norm_delay"][0], 2),
                "starv_t1": round(s["tier_starvation_rate"][0], 3),
                "starv_t2": round(s["tier_starvation_rate"][1], 3),
                **{f"eta_t{i+1}": round(v, 3) for i, v in enumerate(s["tier_completion"]) if i >= 2},
            })

    out = os.path.join("results", "calibration.csv")
    os.makedirs("results", exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("saved:", out)

    ref_rows = [r for r in rows if r["policy"] == args.reference]
    if ref_rows:
        print(f"\nSuggested contracts per point (reference = {args.reference}):")
        print(f"{'point':>10s} {'util':>6s} {'drift':>6s} {'eta_min,1':>9s} "
              f"{'eta_min,2':>9s} {'t_max,1':>8s} {'t_max,2':>8s}")
        for r in ref_rows:
            print(f"{r['value']:>10g} {r['edge_pool_utilization']:>6.2f} "
                  f"{str(r['negative_drift']):>6s} "
                  f"{0.85 * r['eta_t1']:>9.3f} {0.85 * r['eta_t2']:>9.3f} "
                  f"{1.15 * r['tbar_t1']:>8.3f} {1.15 * r['tbar_t2']:>8.3f}")
        print("\nPick the point whose utilization is binding (0.85-0.95) with "
              "negative_drift=True; contracts must leave headroom below the "
              "top reference policy yet bind the pure-cost policy (none).")


if __name__ == "__main__":
    main()
