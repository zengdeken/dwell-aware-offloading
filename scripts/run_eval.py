import json
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params, build_parser
from src.runner import evaluate


def main():
    argv = sys.argv[1:]
    ns = build_parser().parse_args(argv)

    run_dir = os.path.join(ns.out_root or "results", ns.run_name or "vq_default")
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg_path):
        cfg = Params.load(cfg_path)          # scenario dims come from the trained run
    else:
        cfg = Params().finalize()

    # explicit CLI flags override the stored config
    for f in fields(cfg):
        v = getattr(ns, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    if ns.tier_probs:
        probs = [float(x) for x in ns.tier_probs.split(",")]
        s = sum(probs)
        cfg.tier_probs = [x / s for x in probs]

    if cfg.policy == "ppo" and not os.path.exists(os.path.join(run_dir, "agent.pt")):
        raise FileNotFoundError(
            f"no trained agent under {run_dir}; run run_train.py first "
            f"or pass --policy static/greedy/random/edge_only")

    summary = evaluate(cfg.finalize())
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_std")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
