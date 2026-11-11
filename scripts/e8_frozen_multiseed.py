"""E8 frozen multi-seed verification.

Purpose: the E8 D_frozen result used only phase2 D_s1234 weights — the
single best D seed. This run re-verifies the three frozen strategies with
ALL THREE training seeds' own weights to rule out seed-selection bias
before any D-reframing of the paper method.

Design (pre-specified):
  strategies : A_vq_agingvq | B_fixed_agingconst (lambda_f=20) |
               D_fixed_agingvq (lambda_f=20)
  weights    : results/e7_phase2/<cell>_s{1234,2234,3234}_e1000/agent.pt,
               each seed with ITS OWN config.json (never mixed)
  contracts  : K0..K3 (same four as E8)
  per item   : NO training / NO lambda tuning; stochastic policy; Z/Y=0
               cold start; existing per-tier steady-state burn-in;
               eval_seed=2345
  outputs    : results/e8_frozen_multiseed/results.json + summary.csv
               (+ per-worker shard files; workers never write shared JSON)

  D-reframing gate (evaluated in the summary stage):
    G1  per contract, >=2/3 D seeds strict AND contract-stationary;
    G2  D beats B_frozen on the majority of contracts for >=2/3 seeds;
    G3  no catastrophic seed divergence;
    G4  mean gap to the existing B_retuned oracle reported.

Usage:
  python scripts/e8_frozen_multiseed.py --shard i/N     # worker
  python scripts/e8_frozen_multiseed.py --stage summary # merge + gates
"""

import argparse
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params
from src.runner import evaluate

SCHEMA = "e8fms-v1"
ROOT = "results/e8_frozen_multiseed"
SEEDS = [1234, 2234, 3234]
EVAL_SEED = 2345
STRATEGIES = [
    ("A", "A_vq_agingvq", None),
    ("B", "B_fixed_agingconst", 20.0),
    ("D", "D_fixed_agingvq", 20.0),
]
CONTRACTS = {
    "K0_base":      {"eta_min": [0.38, 0.55], "t_max": [2.00, 1.75]},
    "K1_loose_eta": {"eta_min": [0.35, 0.52], "t_max": [2.00, 1.75]},
    "K2_tight_eta": {"eta_min": [0.41, 0.58], "t_max": [2.00, 1.75]},
    "K3_tight_dly": {"eta_min": [0.38, 0.55], "t_max": [1.85, 1.55]},
}
ARTIFACTS = ["config.json", "evaluation.json"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        values = list(data.values()) if isinstance(data, dict) else data
        return {r["key"]: r for r in values}
    return {}


def work_items():
    items = []
    for sname, cell, pen in STRATEGIES:
        for seed in SEEDS:
            for cname in CONTRACTS:
                items.append((sname, cell, pen, seed, cname))
    return items


def run_worker(shard_i, shard_n):
    os.makedirs(os.path.join(ROOT, "workers"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    wfile = os.path.join(ROOT, "workers", f"w{shard_i}.json")
    records = load_json(wfile)

    items = work_items()
    for idx, (sname, cell, pen, seed, cname) in enumerate(items):
        if idx % shard_n != shard_i:
            continue
        key = f"{sname}_s{seed}_{cname}"
        src = os.path.join("results", "e7_phase2", f"{cell}_s{seed}_e1000")
        weights = os.path.join(src, "agent.pt")
        cfg_path = os.path.join(src, "config.json")
        if not (os.path.exists(weights) and os.path.exists(cfg_path)):
            print(f"[fms w{shard_i}] {key}: missing phase2 artifacts; skipped",
                  flush=True)
            continue
        cfg_sha = sha256_file(cfg_path)
        w_sha = sha256_file(weights)
        run_dir = os.path.join(ROOT, "runs", key)
        artifacts_ok = all(os.path.exists(os.path.join(run_dir, f))
                           for f in ARTIFACTS)
        if key in records \
                and records[key].get("cfg_sha") == cfg_sha \
                and records[key].get("weights_sha") == w_sha \
                and artifacts_ok:
            print(f"[fms w{shard_i}] skip {key} (signature + artifacts)",
                  flush=True)
            continue

        cfg = Params.load(cfg_path)
        c = CONTRACTS[cname]
        cfg.eta_min = c["eta_min"]
        cfg.t_max = c["t_max"]
        cfg.policy_mode = "stochastic"
        cfg.eval_seed = EVAL_SEED
        cfg.run_name = f"e8_frozen_multiseed/runs/{key}"
        cfg = cfg.finalize()
        s = evaluate(cfg, weights_from=weights)
        e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
        rec = {
            "key": key, "strategy": sname, "cell": cell, "seed": seed,
            "contract": cname, "eval_seed": EVAL_SEED,
            "cfg_sha": cfg_sha, "weights_sha": w_sha,
            "violation": s["violation"], "cost": s["cost"],
            "tier_completion": s["tier_completion"],
            "tier_norm_delay": s["tier_norm_delay"],
            "tier_p95_norm_delay": s["tier_p95_norm_delay"],
            "tier_starvation_rate": s["tier_starvation_rate"],
            "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                        and e2 >= cfg.eta_min[1]),
            "physical_stationary": s.get("physical_stationary"),
            "price_stationary": s.get("price_stationary"),
            "contract_stationary": s.get("contract_stationary"),
            "cold_start_violation": (s.get("cold_start", {})
                                     .get("violation")),
            "total_burn_slots": s.get("total_burn_slots"),
            "burn_stable": s.get("burn_stable"),
        }
        # merge into this worker's OWN file only (shared JSON untouched)
        cur = load_json(wfile)
        cur[key] = rec
        atomic_write(wfile, list(cur.values()))
        print(f"[fms w{shard_i}] done {key}: viol={rec['violation']:.4f} "
              f"strict={rec['strict_contract_met']} "
              f"stat={rec['contract_stationary']}", flush=True)


def run_summary():
    records = {}
    wdir = os.path.join(ROOT, "workers")
    for f in sorted(os.listdir(wdir)) if os.path.isdir(wdir) else []:
        if f.endswith(".json"):
            records.update(load_json(os.path.join(wdir, f)))
    atomic_write(os.path.join(ROOT, "results.json"), list(records.values()))
    print(f"[fms] merged {len(records)}/36 records")

    # summary.csv: per strategy x contract, seed rows
    with open(os.path.join(ROOT, "summary.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "seed", "contract", "violation", "cost",
                    "eta1", "eta2", "strict", "contract_stationary",
                    "cold_start_violation", "total_burn_slots"])
        for r in sorted(records.values(), key=lambda x: (x["strategy"],
                                                         x["seed"],
                                                         x["contract"])):
            w.writerow([r["strategy"], r["seed"], r["contract"],
                        f"{r['violation']:.4f}", f"{r['cost']:.3f}",
                        f"{r['tier_completion'][0]:.4f}",
                        f"{r['tier_completion'][1]:.4f}",
                        int(r["strict_contract_met"]),
                        int(bool(r["contract_stationary"])),
                        f"{r['cold_start_violation']:.4f}",
                        r["total_burn_slots"]])

    # aggregate table + gates
    print("\n=== per-contract mean±std over 3 training seeds ===")
    print(f"{'strat':<4}{'contract':<15}{'violation':<18}{'strict':<8}"
          f"{'stationary':<12}{'cold-start viol':<16}")
    agg = {}
    for sname, _, _ in STRATEGIES:
        for cname in CONTRACTS:
            rows = [r for r in records.values()
                    if r["strategy"] == sname and r["contract"] == cname]
            if not rows:
                continue
            v = [r["violation"] for r in rows]
            agg[(sname, cname)] = rows
            print(f"{sname:<4}{cname:<15}"
                  f"{np.mean(v):.4f}±{np.std(v):.4f}   "
                  f"{sum(1 for r in rows if r['strict_contract_met'])}/3    "
                  f"{sum(1 for r in rows if r['contract_stationary'])}/3      "
                  f"{np.mean([r['cold_start_violation'] for r in rows]):.3f}")

    print("\n=== per-seed paired deltas (D - A, D - B; negative = D better) ===")
    for other in ["A", "B"]:
        for seed in SEEDS:
            line = f"D-{other} s{seed}: "
            for cname in CONTRACTS:
                rd = next((r for r in records.values()
                           if r["strategy"] == "D" and r["seed"] == seed
                           and r["contract"] == cname), None)
                ro = next((r for r in records.values()
                           if r["strategy"] == other and r["seed"] == seed
                           and r["contract"] == cname), None)
                if rd and ro:
                    line += (f"{cname.split('_')[0]}:"
                             f"{rd['violation'] - ro['violation']:+.3f} ")
            print(line)

    # ---- pre-specified gates ----
    print("\n=== D-reframing gates ===")
    g1 = True
    for cname in CONTRACTS:
        rows = agg.get(("D", cname), [])
        ok = (sum(1 for r in rows if r["strict_contract_met"]
                  and r["contract_stationary"]) >= 2)
        g1 &= ok
        print(f"  G1 {cname}: strict+stationary "
              f"{sum(1 for r in rows if r['strict_contract_met'] and r['contract_stationary'])}/3 "
              f"{'PASS' if ok else 'FAIL'}")
    wins = 0
    for cname in CONTRACTS:
        better_seeds = 0
        for seed in SEEDS:
            rd = next((r for r in agg.get(("D", cname), [])
                       if r["seed"] == seed), None)
            rb = next((r for r in agg.get(("B", cname), [])
                       if r["seed"] == seed), None)
            if rd and rb and rd["violation"] < rb["violation"]:
                better_seeds += 1
        if better_seeds >= 2:
            wins += 1
    g2 = wins >= 3   # majority of the four contracts
    print(f"  G2 D beats B_frozen >=2/3 seeds on {wins}/4 contracts "
          f"{'PASS' if g2 else 'FAIL'}")
    all_d = [r["violation"] for r in records.values() if r["strategy"] == "D"]
    med = float(np.median(all_d)) if all_d else 0.0
    catastrophic = [r["key"] for r in records.values()
                    if r["strategy"] == "D"
                    and (r["violation"] > 3.0 * max(med, 1e-9)
                         or not r["contract_stationary"])]
    g3 = not catastrophic
    print(f"  G3 catastrophic D seeds: {catastrophic or 'none'} "
          f"{'PASS' if g3 else 'FAIL'}")

    # G4: gap to the existing B_retuned oracle (E8 results, not re-run)
    e8_path = os.path.join("results", "e8_transfer", "e8_results.json")
    if os.path.exists(e8_path):
        e8 = load_json(e8_path)
        gaps = []
        for cname in CONTRACTS:
            d_v = np.mean([r["violation"] for r in agg.get(("D", cname), [])])
            b_v = [r["violation"] for r in e8.values()
                   if r.get("strategy") == "B_retuned" and r["contract"] == cname]
            if b_v:
                gaps.append(d_v - np.mean(b_v))
        if gaps:
            print(f"  G4 mean D-vs-B_retuned gap: {np.mean(gaps):+.4f} "
                  f"(positive = D worse than oracle; informational)")
    verdict = g1 and g2 and g3
    print(f"\n  D-REFRAMING GATE: {'PASS' if verdict else 'FAIL'}")
    with open(os.path.join(ROOT, "gate.txt"), "w", encoding="utf-8") as f:
        f.write(f"G1={g1} G2={g2} G3={g3}\nVERDICT="
                f"{'PASS' if verdict else 'FAIL'}\n")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=str, default=None, help="i/N worker mode")
    ap.add_argument("--stage", type=str, default="worker",
                    choices=["worker", "summary"])
    args = ap.parse_args()
    if args.stage == "summary":
        run_summary()
    else:
        i, n = (int(x) for x in args.shard.split("/"))
        run_worker(i, n)


if __name__ == "__main__":
    main()
