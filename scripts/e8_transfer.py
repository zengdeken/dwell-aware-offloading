"""E8 contract-transfer experiment (pre-specified,).

Four feasible contracts (greedy-witness verified), no post-hoc points:
  K0 base            eta=[0.38,0.55] tmax=[2.00,1.75]
  K1 loose eta       eta=[0.35,0.52] tmax unchanged
  K2 tight eta       eta=[0.41,0.58] tmax unchanged
  K3 tight delay     eta unchanged   tmax=[1.85,1.55]

Per contract, five strategies (identical task streams + eval seeds):
  A_frozen    phase2 A weights (K0 training), zero-shot
  B_frozen    phase2 B (lambda=20) weights, zero-shot
  D_frozen    phase2 D (lambda=20 + price aging) weights, zero-shot
  A_retrain   A retrained ON this contract (upper reference)
  B_retuned   lambda re-scanned on the INDEPENDENT seed 9999 (oracle),
              retrained, then evaluated here

Reported per (strategy, contract): strict-contract rate, stationarity,
steady violation, cost, cold-start cumulative violation, time-to-steady,
retuning runs/time. PRIMARY metric: mean ADAPTATION LOSS over the four
contracts (no single-contract conclusions).

E8 success conditions (pre-specified):
  S1  A_frozen beats B_frozen on the majority of K1/K2/K3;
  S2  A_frozen's gap to B_retuned is clearly smaller than B_frozen's;
  S3  A_frozen keeps physical AND price stationarity;
  S4  A_frozen beats D_frozen (else the contribution belongs to the
      price-driven aging mechanism layer, not the VQ reward).
  If D_frozen is best -> reframe as "fixed task reward + dynamic price
  mechanism layer". If B_frozen/retuned always best -> option (c).

Usage:
  python scripts/e8_transfer.py            # full run (resume-safe)
  python scripts/e8_transfer.py --stage oracle   # only the lambda scans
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

SCHEMA = "e8-v1"
ROOT = "results/e8_transfer"
ORACLE_SEED = 9999
LAMBDA_GRID = [5.0, 20.0, 50.0, 100.0, 200.0]
SEEDS = [1234, 2234, 3234]     # same training seeds as phase2 (pairing)
EVAL_SEED = 2345               # frozen cfg eval seeds kept per-run

CONTRACTS = {
    "K0_base":      {"eta_min": [0.38, 0.55], "t_max": [2.00, 1.75]},
    "K1_loose_eta": {"eta_min": [0.35, 0.52], "t_max": [2.00, 1.75]},
    "K2_tight_eta": {"eta_min": [0.41, 0.58], "t_max": [2.00, 1.75]},
    "K3_tight_dly": {"eta_min": [0.38, 0.55], "t_max": [1.85, 1.55]},
}

# frozen weight sources (phase2 runs, K0-trained, artifacts complete)
FROZEN = {
    "A_frozen": ("A_vq_agingvq", "vq", "vq", None),
    "B_frozen": ("B_fixed_agingconst", "fixed", "constant", 20.0),
    "D_frozen": ("D_fixed_agingvq", "fixed", "vq", 20.0),
}


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def metrics(cfg, s, extra=None):
    e1, e2 = s["tier_completion"][0], s["tier_completion"][1]
    d = {
        "violation": s["violation"],
        "cost": s["cost"],
        "tier_completion": s["tier_completion"],
        "tier_norm_delay": s["tier_norm_delay"],
        "tier_p95_norm_delay": s["tier_p95_norm_delay"],
        "tier_starvation_rate": s["tier_starvation_rate"],
        "physical_stationary": s.get("physical_stationary"),
        "price_stationary": s.get("price_stationary"),
        "contract_stationary": s.get("contract_stationary"),
        "strict_contract_met": bool(e1 >= cfg.eta_min[0]
                                    and e2 >= cfg.eta_min[1]),
        "cold_start_cum_violation": (
            s.get("cold_start", {}).get("violation")),
        "total_burn_slots": s.get("total_burn_slots"),
        "burn_stable": s.get("burn_stable"),
    }
    if extra:
        d.update(extra)
    return d


def load_records(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # record files are lists; the selected-lambda file is a dict
        # {contract: record} - both must load
        values = list(data.values()) if isinstance(data, dict) else data
        return {r["key"]: r for r in values}
    return {}


def merge_write(path, rec):
    """Parallel-safe record commit: re-read the CURRENT file, merge this
    one record, atomic-replace. Without this, a worker's startup snapshot
    would erase records completed by other workers in the meantime."""
    cur = load_records(path)
    cur[rec["key"]] = rec
    atomic_write(path, list(cur.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000,
                    help="training budget for retrain/oracle runs")
    ap.add_argument("--stage", type=str, default="all",
                    choices=["all", "oracle", "frozen", "retrain", "select"])
    ap.add_argument("--shard", type=str, default="0/1",
                    help="i/N parallel sharding: this worker takes every "
                         "N-th work item (safe with the record-skip logic)")
    ap.add_argument("--out", type=str,
                    default=os.path.join(ROOT, "e8_results.json"))
    ap.add_argument("--oracle_out", type=str,
                    default=os.path.join(ROOT, "oracle_lambdas.json"))
    args = ap.parse_args()

    os.makedirs(ROOT, exist_ok=True)
    records = load_records(args.out)
    sh_i, sh_n = (int(x) for x in args.shard.split("/"))
    def mine(idx):
        return idx % sh_n == sh_i

    # ---------------- stage 1: oracle lambda per contract ----------------
    oracle = load_records(args.oracle_out)
    if args.stage == "select":
        # single-process selection over the COMPLETE oracle grid (parallel
        # workers must never compute this from a partial view)
        for cname in CONTRACTS:
            need = {f"oracle_{cname}_lam{lam:g}" for lam in LAMBDA_GRID}
            missing = need - set(oracle)
            if missing:
                print(f"[e8-select] {cname}: grid incomplete, missing "
                      f"{sorted(missing)} - rerun after stage oracle",
                      flush=True)
        selected = {}
        for cname in CONTRACTS:
            rows = [r for k, r in oracle.items() if r["contract"] == cname]
            if not rows:
                continue
            ok = [r for r in rows if r["contract_stationary"]
                  and r["strict_contract_met"]]
            if ok:
                sel = min(ok, key=lambda r: r["cost"])
                sel["rule"] = "stationary+strict, lowest cost"
            else:
                appr = [r for r in rows if r["contract_stationary"]]
                if appr:
                    sel = min(appr, key=lambda r: r["violation"])
                    sel["rule"] = "stationary, lowest violation (strict unmet)"
                else:
                    sel = min(rows, key=lambda r: r["violation"])
                    sel["rule"] = "lowest violation (no stationary point)"
            selected[cname] = sel
            print(f"[e8-select] {cname}: lambda*={sel['lambda_f']:g} "
                  f"({sel['rule']})", flush=True)
        atomic_write(args.oracle_out.replace(".json", "_selected.json"),
                     selected)
        return
    if args.stage in ("all", "oracle"):
        wi = 0
        for cname, c in CONTRACTS.items():
            for lam in LAMBDA_GRID:
                okey = f"oracle_{cname}_lam{lam:g}"
                wi += 1
                if okey in oracle or not mine(wi):
                    continue
                cfg = Params().finalize()
                cfg.reward_mode = "fixed"
                cfg.aging_mode = "constant"
                cfg.fixed_penalty = lam
                cfg.eta_min = c["eta_min"]
                cfg.t_max = c["t_max"]
                cfg.episodes = args.episodes
                cfg.seed = ORACLE_SEED
                cfg.run_name = f"{ROOT}/oracleB_{cname}_lam{lam:g}"
                cfg = cfg.finalize()
                t0 = time.time()
                train(cfg)
                s = evaluate(cfg)
                orec = {
                    "key": okey, "contract": cname, "lambda_f": lam,
                    "seed": ORACLE_SEED,
                    **metrics(cfg, s, {"wall_minutes":
                                       round((time.time() - t0) / 60, 1)}),
                }
                oracle[okey] = orec
                merge_write(args.oracle_out, orec)
                print(f"[e8-oracle] {okey}: viol={s['violation']:.4f} "
                      f"strict={oracle[okey]['strict_contract_met']}",
                      flush=True)
        # selection moved to the dedicated --stage select (race fix)

    # ---------------- stage 2: frozen zero-shot ----------------
    if args.stage in ("all", "frozen"):
        wi = 0
        for sname, (cell, mode, aging, pen) in FROZEN.items():
            for cname, c in CONTRACTS.items():
                key = f"{sname}_{cname}"
                wi += 1
                if key in records or not mine(wi):
                    continue
                seed = SEEDS[0]     # frozen weights from the phase2 seed-1234 runs
                src = os.path.join("results", "e7_phase2",
                                   f"{cell}_s{seed}_e{args.episodes}")
                if not os.path.exists(os.path.join(src, "agent.pt")):
                    print(f"[e8-frozen] missing weights {src}; skipped")
                    continue
                cfg = Params.load(os.path.join(src, "config.json"))
                cfg.eta_min = c["eta_min"]
                cfg.t_max = c["t_max"]
                cfg.run_name = f"{ROOT}/{sname}_{cname}"
                cfg = cfg.finalize()
                s = evaluate(cfg, weights_from=os.path.join(src, "agent.pt"))
                rec = {
                    "key": key, "strategy": sname, "contract": cname,
                    "weights_from": src, **metrics(cfg, s)}
                records[key] = rec
                merge_write(args.out, rec)
                print(f"[e8-frozen] {key}: viol={s['violation']:.4f} "
                      f"strict={records[key]['strict_contract_met']}",
                      flush=True)

    # ---------------- stage 3: A retrained + B retuned (per contract) ----
    if args.stage in ("all", "retrain"):
        sel_path = args.oracle_out.replace(".json", "_selected.json")
        # the selected file is a {contract: record} dict - load RAW and keep
        # the contract keys (load_records re-keys by record key and would
        # break the cname lookup)
        selected = {}
        if os.path.exists(sel_path):
            with open(sel_path, encoding="utf-8") as f:
                selected = json.load(f)
        wi = 0
        for cname, c in CONTRACTS.items():
            for seed in SEEDS:
                key = f"A_retrain_{cname}_s{seed}"
                wi += 1
                if key in records or not mine(wi):
                    continue
                cfg = Params().finalize()
                cfg.reward_mode = "vq"
                cfg.aging_mode = "vq"
                cfg.eta_min = c["eta_min"]
                cfg.t_max = c["t_max"]
                cfg.episodes = args.episodes
                cfg.seed = seed
                cfg.run_name = f"{ROOT}/{key}"
                cfg = cfg.finalize()
                train(cfg)
                s = evaluate(cfg)
                rec = {
                    "key": key, "strategy": "A_retrain", "contract": cname,
                    "seed": seed, **metrics(cfg, s)}
                records[key] = rec
                merge_write(args.out, rec)
                print(f"[e8] {key}: viol={s['violation']:.4f}", flush=True)
            # B retuned with the contract's oracle lambda
            # B_retuned requires a COMPLETE oracle grid and a selected
            # lambda for this contract (race fix: never train on a
            # partial-grid selection)
            oracle_now = load_records(args.oracle_out)
            need = {f"oracle_{cname}_lam{l:g}" for l in LAMBDA_GRID}
            if cname not in selected or (need - set(oracle_now)):
                missing = sorted(need - set(oracle_now))
                print(f"[e8] B_retuned {cname}: oracle grid incomplete "
                      f"({len(missing)} missing) - run --stage select after "
                      f"the oracle stage", flush=True)
                continue
            lam = selected[cname]["lambda_f"]
            for seed in SEEDS:
                key = f"B_retuned_{cname}_s{seed}"
                wi += 1
                if key in records or not mine(wi):
                    continue
                cfg = Params().finalize()
                cfg.reward_mode = "fixed"
                cfg.aging_mode = "constant"
                cfg.fixed_penalty = lam
                cfg.eta_min = c["eta_min"]
                cfg.t_max = c["t_max"]
                cfg.episodes = args.episodes
                cfg.seed = seed
                cfg.run_name = f"{ROOT}/{key}"
                cfg = cfg.finalize()
                train(cfg)
                s = evaluate(cfg)
                rec = {
                    "key": key, "strategy": "B_retuned",
                    "contract": cname, "seed": seed,
                    "lambda_f": lam, **metrics(cfg, s)}
                records[key] = rec
                merge_write(args.out, rec)
                print(f"[e8] {key}: viol={s['violation']:.4f}", flush=True)

    print(f"[e8] records: {len(records)} -> {args.out}")


if __name__ == "__main__":
    main()
