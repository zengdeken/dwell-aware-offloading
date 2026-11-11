"""Zero-shot evaluation on pre-specified unseen QoS contracts."""

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.eval_metrics import contract_metrics
from src.runner import evaluate


UNSEEN_CONTRACTS = {
    # Midpoint interpolation across the completion and delay perturbations.
    "K4_interp_mixed": {
        "eta_min": [0.395, 0.565],
        "t_max": [1.925, 1.65],
    },
    # Jointly tighter but still below the frozen greedy-witness frontier
    # eta=[0.446,0.644], delay=[1.721,1.332].
    "K5_tight_mixed": {
        "eta_min": [0.42, 0.60],
        "t_max": [1.80, 1.50],
    },
}


def atomic_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def evaluate_family(lam, block, seed, source_root, model_root, out_root,
                    smoke=False):
    source_dir = (os.path.join(model_root, f"lambda{lam}_b{block}_s{seed}")
                  if model_root else os.path.join(
                      source_root, f"longblock_joint{lam}",
                      f"lambda{lam}_b{block}_s{seed}"))
    weights = os.path.join(source_dir, "agent.pt")
    cfg_path = os.path.join(source_dir, "config.json")
    if not os.path.exists(weights) or not os.path.exists(cfg_path):
        raise FileNotFoundError(source_dir)

    base = Params.load(cfg_path)
    rows = []
    for cname, spec in UNSEEN_CONTRACTS.items():
        cfg = copy.deepcopy(base)
        cfg.eta_min = list(spec["eta_min"])
        cfg.t_max = list(spec["t_max"])
        cfg.out_root = out_root
        cfg.run_name = os.path.join(
            f"lambda{lam}_b{block}_s{seed}", cname)
        if smoke:
            cfg.eval_episodes = 2
            cfg.min_burn_slots = 20
            cfg.burn_window = 10
            cfg.max_burn_slots = 30
        cfg = cfg.finalize()
        summary = evaluate(cfg, weights_from=weights)
        compliance = contract_metrics(
            summary["tier_completion"], summary["tier_norm_delay"],
            spec["eta_min"], spec["t_max"],
            summary.get("contract_stationary"))
        rows.append({
            "strategy": f"joint_fixed_lambda{lam}",
            "seed": seed,
            "contract": cname,
            "source_weights": source_dir,
            "cost": summary["cost"],
            "violation": summary["violation"],
            "tier_completion": summary["tier_completion"],
            "tier_norm_delay": summary["tier_norm_delay"],
            "physical_stationary": summary.get("physical_stationary"),
            "price_stationary": summary.get("price_stationary"),
            "contract_stationary": summary.get("contract_stationary"),
            "total_burn_slots": summary.get("total_burn_slots"),
            **compliance,
        })
    aggregate = os.path.join(
        out_root, f"lambda{lam}_b{block}_s{seed}", "unseen_eval.json")
    atomic_json(aggregate, rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lambdas", default="50,100")
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--source_root", default="results")
    ap.add_argument(
        "--model_root", default=None,
        help="directory directly containing lambda{L}_b{B}_s{seed} runs",
    )
    ap.add_argument("--out_root", default="results/unseen_contracts")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    all_rows = []
    for lam in [int(x) for x in args.lambdas.split(",") if x.strip()]:
        all_rows.extend(evaluate_family(
            lam, args.block, args.seed, args.source_root, args.model_root,
            args.out_root, args.smoke))
    passed = sum(r["valid_full_contract_met"] for r in all_rows)
    print(f"[unseen] seed={args.seed} valid FullStrict "
          f"{passed}/{len(all_rows)}")


if __name__ == "__main__":
    main()
