"""300-episode short-run gate.

Trains the PPO policy at the calibrated operating point with the planned
config and evaluates every gate criterion:

  G1  deterministic eval meets/approaches contracts: eta1 >= 0.35, eta2 >= 0.50
  G2  last 1/3 Z/Y slope significantly close to 0
  G3  violation declining without plateau rebound
  G4  normalized VMAE stays < 0.15 (mean over the last third of updates)
  G5  critic clip fraction < 0.5
  G6  mean KL in [0.001, 0.015]; offload ratio not collapsed

Usage:
  python scripts/gate300.py --episodes 300 --run_name gate300
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.config import Params
from src.env import QoSOffloadEnv
from src.runner import evaluate, train


def slope(x):
    t = np.arange(len(x), dtype=float)
    return float(np.polyfit(t, np.asarray(x, dtype=float), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--time_slots", type=int, default=100)
    ap.add_argument("--run_name", type=str, default="gate300")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eta1_gate", type=float, default=0.35)
    ap.add_argument("--eta2_gate", type=float, default=0.50)
    ap.add_argument("--actor_lr", type=float, default=None,
                    help="escalation option: 6e-4 (escalate if KL<0.003 and plateau)")
    ap.add_argument("--target_kl", type=float, default=None,
                    help="escalation option: 0.015 per-epoch KL early stop")
    ap.add_argument("--eval_only", action="store_true",
                    help="skip training; evaluate the existing run")
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run to --episodes (full state)")
    args = ap.parse_args()

    cfg = Params().finalize()
    cfg.episodes = args.episodes
    cfg.time_slots = args.time_slots
    cfg.run_name = args.run_name
    cfg.seed = args.seed
    if args.actor_lr is not None:
        cfg.actor_lr = args.actor_lr
    if args.target_kl is not None:
        cfg.target_kl = args.target_kl
    cfg = cfg.finalize()
    print(f"[gate] update_every={cfg.update_every} episodes={cfg.episodes} "
          f"S={cfg.reward_scale:g} eta_min={cfg.eta_min} t_max={cfg.t_max} "
          f"actor_lr={cfg.actor_lr:g} target_kl={cfg.target_kl:g}")

    if args.eval_only and os.path.exists(
            os.path.join(cfg.out_root, cfg.run_name, "agent.pt")):
        import json as _json
        with open(os.path.join(cfg.out_root, cfg.run_name,
                               "history.json"), encoding="utf-8") as f:
            h = _json.load(f)
        s = evaluate(cfg)
    else:
        h = train(cfg, resume=args.resume)
        s = evaluate(cfg)
    upd = [e for e in h if e["update_applied"]]
    # separate the two "last 1/3" index bases (review fix): history rows
    # for prices/queues/rho, update rows for KL/VMAE/critic clip
    h_third = max(1, len(h) // 3)
    u_third = max(1, len(upd) // 3)

    # G0 physical queues first (review: gate order - physical slope first)
    lqn = np.array([e["local_queue_norm"] for e in h])
    ehn = np.array([e["edge_high_queue_norm"] for e in h])
    eln = np.array([e["edge_low_queue_norm"] for e in h])
    n_last3 = len(h) - h_third
    phys_slopes = [slope(lqn[n_last3:]), slope(ehn[n_last3:]), slope(eln[n_last3:])]
    g0 = max(abs(s) for s in phys_slopes) < 0.005
    # G7 gate differentiation (review direct gate, evaluated first):
    # q(short task) < q(long task) with |q(short) - q(long)| >= 0.15
    env_p = QoSOffloadEnv(cfg)
    env_p.reset()
    env_p.channel[:] = env_p.path_loss
    env_p.local_q[:] = 0.0
    env_p.Qe_high = 0.0
    env_p.Qe_low = 0.0
    agent = __import__("src.ppo", fromlist=["PPOAgent"]).PPOAgent(cfg)
    agent.load(os.path.join(cfg.out_root, cfg.run_name, "agent.pt"))
    gate_q, gate_det = {}, {}
    for label, d in [("short", 0.02), ("long", 1.4)]:
        env_p.task_d[:] = d
        env_p.task_c[:] = 1000.0 * 1e-9
        env_p.task_tau[:] = d * 1e6 * 1000.0 * 1e-9 / cfg.std_freq
        obs = env_p.current_obs()
        import torch as _t
        with _t.no_grad():
            gate_logits, _, _, _, _ = agent.actor(
                _t.as_tensor(obs, dtype=_t.float32).unsqueeze(0))
        gate_q[label] = float(_t.sigmoid(gate_logits).mean())
        gate_det[label] = float((_t.sigmoid(gate_logits) >= 0.5).float().mean())
    # G7a (main): probabilistic separation; G7b: deterministic threshold
    # places short below and long above 0.5
    g7a = gate_q["long"] - gate_q["short"] >= 0.15
    g7b = gate_det["short"] < 0.5 < gate_det["long"]

    # G1a: training-tail completion (mean over the last h_third chunks)
    tc = np.array([e["tier_completion"] for e in h])
    tail = tc[-h_third:]
    eta1, eta2 = float(tail[:, 0].mean()), float(tail[:, 1].mean())
    # G1b: steady-state STOCHASTIC evaluation completion (main metric)
    eta1b, eta2b = s["tier_completion"][0], s["tier_completion"][1]
    # two thresholds (review contract wording): approach gate for E7
    # start, actual contract floors for the paper acceptance
    g1 = eta1 >= args.eta1_gate and eta2 >= args.eta2_gate
    g1b = eta1b >= args.eta1_gate and eta2b >= args.eta2_gate
    contract1, contract2 = float(cfg.eta_min[0]), float(cfg.eta_min[1])
    g1a_contract = eta1 >= contract1 and eta2 >= contract2
    g1b_contract = eta1b >= contract1 and eta2b >= contract2
    # G2 last-third price slope from history Z_final/Y_final
    zf = np.array([e["Z_final"] for e in h])
    yf = np.array([e["Y_final"] for e in h])
    n3 = len(h) - h_third
    z_slope = float(np.mean([slope(zf[n3:, p]) for p in range(zf.shape[1])]))
    y_slope = float(np.mean([slope(yf[n3:, p]) for p in range(yf.shape[1])]))
    g2 = abs(z_slope) < 0.005 and abs(y_slope) < 0.005
    # G3 violation declining, no plateau rebound in the last third
    v = np.array([e["violation"] for e in h])
    thirds = np.array_split(v, 3)
    g3 = (np.mean(thirds[0]) > np.mean(thirds[1]) > np.mean(thirds[2])
          and np.max(thirds[2]) <= np.max(thirds[1]) * 1.10)
    # G4 normalized VMAE mean of last third
    nv = np.array([e["normalized_value_mae"] for e in upd])
    g4 = float(np.mean(nv[-u_third:])) < 0.15
    # G5 critic clip fraction
    cc = np.array([e["critic_clipfrac"] for e in upd])
    g5 = float(np.mean(cc[-u_third:])) < 0.5
    # G6 KL band and offload ratio
    kl = np.array([e["approx_kl"] for e in upd])
    rho = np.array([e["mean_offload_ratio"] for e in h])
    g6 = (np.mean(kl[-u_third:]) >= 0.001 and np.mean(kl[-u_third:]) <= 0.015
          and 0.1 < float(np.mean(rho[-h_third:])) < 0.9)

    rows = [
        ("G7a gate diff (prob, main)", g7a,
         f"q(long)-q(short)={gate_q['long'] - gate_q['short']:.3f} (>=0.15)"),
        ("G7b gate diff (det, deploy)", g7b,
         f"det short={gate_det['short']:.2f} < 0.5 < long={gate_det['long']:.2f}"),
        ("G0 physical queues", g0,
         f"last-1/3 slope loc={phys_slopes[0]:.5f} hi={phys_slopes[1]:.5f} "
         f"lo={phys_slopes[2]:.5f} (|.|<0.005)"),
        ("G1a train-tail eta (approach)", g1, f"train-tail eta={eta1:.4f}/{eta2:.4f} >= approach [{args.eta1_gate}/{args.eta2_gate}]"),
        ("G1a-contract", g1a_contract, f"train-tail eta >= cfg.eta_min [{contract1}/{contract2}]"),
        ("G1b steady stochastic eta (approach)", g1b, f"steady eta={eta1b:.4f}/{eta2b:.4f} >= approach [{args.eta1_gate}/{args.eta2_gate}]"),
        ("G1b-contract", g1b_contract, f"steady eta >= cfg.eta_min [{contract1}/{contract2}]"),
        ("G2 price slope", g2, f"last-1/3 slope Z={z_slope:.5f}, Y={y_slope:.5f} (|.|<0.005)"),
        ("G3 violation trend", g3, f"thirds={['%.3f' % np.mean(t) for t in thirds]}, max_last<=1.1*max_prev"),
        ("G4 normalized VMAE", g4, f"last-1/3 updates mean={float(np.mean(nv[-u_third:])):.3f} (<0.15)"),
        ("G5 critic clipfrac", g5, f"last-1/3 mean={float(np.mean(cc[-u_third:])):.3f} (<0.5)"),
        ("G6 KL band / rho", g6, f"kl last-1/3={float(np.mean(kl[-u_third:])):.4f} in [0.001,0.015], rho={float(np.mean(rho[-h_third:])):.3f}"),
    ]
    print()
    all_ok = g0 and g7a and True
    for name, ok, detail in rows:
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:20s} {detail}")
    print(f"\nGATE {'PASS' if all_ok else 'FAIL'} "
          f"(escalation note: mean KL {np.mean(kl[-u_third:]):.4f}; "
          f"if < 0.003 and QoS plateaus -> actor_lr 6e-4 + target_kl 0.015)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
