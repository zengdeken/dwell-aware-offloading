"""E7 pilot summary: backfill + paired analysis.

- Backfill: records written before the metadata upgrade get their
  cfg_signature / approach_met / strict_contract_met / eta_margin /
  policy_infeasible fields recomputed from each run's own config.json and
  evaluation.json (the pilot skip logic is signature-aware afterwards).
- Physics handling: a record with non_stationary=true is flagged
  policy_infeasible and EXCLUDED from the paired significance table
  (reported separately), as specified in the plan.
- Output: per-cell per-seed table, A-B / A-C / A-D per-seed paired deltas,
  strict contract status SEPARATE from relative performance conclusions;
  every non-strict record is marked `near contract` or below.

Usage:
  python scripts/pilot_summary.py [--pilot results/e7_pilot/pilot.json]
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params

APPROACH_GATE = (0.35, 0.50)
CELLS = ["A_vq_agingvq", "B_fixed_agingconst", "C_vq_agingconst",
         "D_fixed_agingvq", "E_none_agingnone"]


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


def backfill(records, out_root):
    """Recompute metadata for records written by the pre-upgrade pilot."""
    changed = 0
    for rec in records:
        # re-process when the decomposed fields are missing even if a
        # signature exists (older backfill passes predate the split)
        if (rec.get("cfg_signature") is not None
                and rec.get("contract_stationary") is not None):
            continue
        run_dir = os.path.join(out_root, "e7p_" + rec["key"])
        cfg_path = os.path.join(run_dir, "config.json")
        eval_path = os.path.join(run_dir, "evaluation.json")
        if not (os.path.exists(cfg_path) and os.path.exists(eval_path)):
            print(f"[backfill] missing run artifacts for {rec['key']}; skipped")
            continue
        cfg = Params.load(cfg_path)
        with open(eval_path, encoding="utf-8") as f:
            s = json.load(f)
        e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
        rec["approach_met"] = bool(e1 >= APPROACH_GATE[0] and e2 >= APPROACH_GATE[1])
        rec["strict_contract_met"] = bool(e1 >= cfg.eta_min[0] and e2 >= cfg.eta_min[1])
        rec["eta_margin"] = [e1 - cfg.eta_min[0], e2 - cfg.eta_min[1]]
        rec["cfg_signature"] = cfg_signature(cfg)
        rec["physics_non_stationary"] = bool(s.get("non_stationary"))
        if "physical_stationary" in s:
            rec["physical_stationary"] = bool(s["physical_stationary"])
            rec["price_stationary"] = bool(s["price_stationary"])
            rec["contract_stationary"] = bool(s["contract_stationary"])
            rec["price_z_slopes_per_tier"] = s.get("price_z_slopes_per_tier")
            rec["price_y_slopes_per_tier"] = s.get("price_y_slopes_per_tier")
            rec["local_queue_slopes_per_device"] = s.get("local_queue_slopes_per_device")
        changed += 1
    return changed


def contract_wording(rec):
    """Strict-contract status wording, kept SEPARATE from relative wins."""
    if rec.get("contract_stationary") is False:
        if rec.get("physical_stationary") is False:
            return "PHYSICS NON-STATIONARY"
        if rec.get("price_stationary") is False:
            return "QoS-price non-stationary / contract-violating policy"
        return "non-stationary (undecomposed legacy record)"
    if rec.get("strict_contract_met"):
        return "contract met"
    m = rec.get("eta_margin", [None, None])
    if rec.get("approach_met"):
        return (f"near contract (eta1 {m[0]:+.4f}, eta2 {m[1]:+.4f} vs "
                f"cfg.eta_min)")
    return "below approach gate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=str, default="results/e7_pilot/pilot.json")
    ap.add_argument("--out_root", type=str, default="results")
    args = ap.parse_args()

    with open(args.pilot, encoding="utf-8") as f:
        records = {r["key"]: r for r in json.load(f)}

    n = backfill(list(records.values()), args.out_root)
    if n:
        tmp = args.pilot + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(list(records.values()), f, indent=2)
        os.replace(tmp, args.pilot)
        print(f"[summary] backfilled {n} record(s)")

    print(f"\n=== E7 pilot: {len(records)} records ===")
    for cell in CELLS:
        for key, rec in sorted(records.items()):
            if not key.startswith(cell + "_"):
                continue
            eta = np.round(rec["tier_completion"], 4).tolist()
            starv = np.round(rec["tier_starvation_rate"], 3).tolist()
            print(f"{key:26s} viol={rec['violation']:.4f} eta={eta} "
                  f"starv={starv} stable={rec.get('burn_stable')} "
                  f"| {contract_wording(rec)}")

    # stationarity success as a BINARY outcome: the
    # price-vs-physics decomposition replaces the old infeasibility claim
    print("\n=== stationarity success (binary, per cell) ===")
    for cell in CELLS:
        rows = [r for k, r in sorted(records.items()) if k.startswith(cell + "_")]
        if not rows:
            continue
        phys = sum(1 for r in rows if r.get("physical_stationary"))
        price = sum(1 for r in rows if r.get("price_stationary"))
        both = sum(1 for r in rows if r.get("contract_stationary"))
        print(f"{cell:20s}: physical {phys}/{len(rows)}, price {price}/{len(rows)}, "
              f"contract {both}/{len(rows)}")

    # continuous paired analysis ONLY between contract-stationary policies
    print("\n=== paired per-seed deltas, stationary pairs only "
          "(A - X; negative = A better) ===")
    for other in ["B_fixed_agingconst", "C_vq_agingconst", "D_fixed_agingvq"]:
        print(f"-- A - {other}")
        for seed in [1234, 2234, 3234]:
            ka, kx = f"A_vq_agingvq_s{seed}", f"{other}_s{seed}"
            if ka not in records or kx not in records:
                print(f"  seed {seed}: (missing)")
                continue
            ra, rx = records[ka], records[kx]
            if not (ra.get("contract_stationary")
                    and rx.get("contract_stationary")):
                # excluded from CONTINUOUS statistics; the binary table
                # above already carries the stationarity outcome
                print(f"  seed {seed}: EXCLUDED from continuous stats - "
                      f"partner not contract-stationary; raw: A "
                      f"viol={ra['violation']:.3f} vs X "
                      f"viol={rx['violation']:.3f}")
                continue
            dv = ra["violation"] - rx["violation"]
            ds1 = (ra["tier_starvation_rate"][0]
                   - rx["tier_starvation_rate"][0])
            ds2 = (ra["tier_starvation_rate"][1]
                   - rx["tier_starvation_rate"][1])
            dp95 = (ra["tier_p95_norm_delay"][0]
                    - rx["tier_p95_norm_delay"][0])
            print(f"  seed {seed}: dviol={dv:+.4f} dstarv1={ds1:+.3f} "
                  f"dstarv2={ds2:+.3f} dp95_1={dp95:+.3f}")

    # strict contract status summary, separate from relative conclusions
    print("\n=== strict contract status (independent of relative wins) ===")
    for cell in CELLS:
        rows = [r for k, r in sorted(records.items()) if k.startswith(cell + "_")]
        if not rows:
            continue
        strict = sum(1 for r in rows if r.get("strict_contract_met"))
        appr = sum(1 for r in rows if r.get("approach_met"))
        infeas = sum(1 for r in rows if not r.get("contract_stationary"))
        margins = [r.get("eta_margin") for r in rows if r.get("eta_margin")]
        mtxt = (f"margin range [{np.min([m[0] for m in margins]):+.4f},"
                f"{np.max([m[0] for m in margins]):+.4f}] / "
                f"[{np.min([m[1] for m in margins]):+.4f},"
                f"{np.max([m[1] for m in margins]):+.4f}]") if margins else "n/a"
        print(f"{cell:20s}: strict {strict}/{len(rows)}, approach {appr}/{len(rows)}, "
              f"non-stationary {infeas}/{len(rows)} | eta margin vs cfg.eta_min {mtxt}")


if __name__ == "__main__":
    main()
