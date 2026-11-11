"""P3 round-5 regressions: physical Lyapunov drift term, power masking,
capacity-driven warm start.

Review requirements:
  - empty queues + overload -> dLphy > 0;
  - raising effective offload lowers the LOCAL physical drift;
  - draining backlog -> dLphy < 0;
  - reward uses pre-update Z/Y and the EXACT dLphy;
  - an all-local device's latent power does not change the log-prob;
  - the initialized policy's expected effective offload is above the local
    stability floor;
  - physical queue ledger conservation still passes (E0 suite).

Run:  python tests/test_p3g_physical.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.env import QoSOffloadEnv
from src.ppo import PPOAgent
from src.runner import train


def _env(**overrides):
    cfg = Params().finalize()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return QoSOffloadEnv(cfg.finalize())


def _env_action(cfg, rho=1.0, power=1.0):
    a = np.full(cfg.devices * (cfg.tasks_per_slot + 1), rho, dtype=float)
    a.reshape(cfg.devices, cfg.tasks_per_slot + 1)[:, -1] = power
    return a


def test_overload_empty_queue_positive_drift():
    """Empty queues + arrivals beyond capacity: L(t)=0, L(t+1)>0 -> drift>0."""
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    env.reset()
    env.task_tier[:] = 0
    env.task_d[:] = 4.0                       # heavy local work
    env.task_c[:] = 1500.0 * 1e-9
    env.channel[:] = 1e6
    env.Qe_high = 0.0
    env.Qe_low = 0.0
    env.local_q[:] = 0.0
    obs, r, done, info = env.step(np.zeros(cfg.devices * (cfg.tasks_per_slot + 1)))
    assert info["physical_drift"] > 0.0, (
        f"overload on empty queues gave drift {info['physical_drift']}")


def test_higher_offload_lowers_local_drift():
    """Raising the effective offload ratio lowers the LOCAL drift component."""
    cfg = Params().finalize()

    def local_drift(rho):
        env = _env(seed=11)
        env.reset()
        env.task_tier[:] = 0
        env.task_d[:] = 4.0
        env.task_c[:] = 1500.0 * 1e-9
        env.channel[:] = 1e6
        env.local_q[:] = 0.0
        env.Qe_low = 0.0
        tot = 0.0
        for t in range(10):
            obs, r, done, info = env.step(_env_action(env.cfg, rho=rho))
            led = info["ledger"]["local"]
            c = env.cap_loc
            tot += 0.5 * float(np.sum((led[:, 3] / c) ** 2 - (led[:, 0] / c) ** 2))
        return tot

    assert local_drift(0.95) < local_drift(0.05), (
        "higher offload did not lower the local physical drift")


def test_drain_backlog_negative_drift():
    """Pre-existing backlog with light arrivals: queues drain -> drift < 0."""
    cfg = Params().finalize()
    env = _env(seed=15)
    env.reset()
    env.task_tier[:] = 0
    env.task_d[:] = 0.05
    env.task_c[:] = 200.0 * 1e-9
    env.channel[:] = 1e6
    env.Qe_low = 10.0
    env.local_q[:] = 0.0
    obs, r, done, info = env.step(_env_action(env.cfg, rho=1.0))
    assert info["physical_drift"] < 0.0, (
        f"draining backlog gave drift {info['physical_drift']}")


def test_reward_uses_pre_update_prices_and_exact_drift():
    """reward == -(V*cost + Z_pre.gz + Y_pre.gy + lambda_phy*(L_post-L_pre))
    with L recomputed from the conservation ledger."""
    cfg = Params().finalize()
    env = _env(seed=21, reward_mode="vq")
    env.reset()
    rng = np.random.default_rng(3)
    for t in range(10):
        z_pre = env.Z.copy()
        y_pre = env.Y.copy()
        led_pre = (env.local_q.copy(), env.Qe_high, env.Qe_low)
        act = rng.uniform(0.0, 1.0, cfg.devices * (cfg.tasks_per_slot + 1))
        obs, reward, done, info = env.step(act)
        led = info["ledger"]
        l_pre = env.physical_lyapunov(led_pre[0], led_pre[1], led_pre[2])
        l_post = env.physical_lyapunov(led["local"][:, 3], led["edge_high"][3],
                                       led["edge_low"][3])
        expected = -(cfg.V * info["cost"]
                     + float(np.dot(z_pre, info["gz"]))
                     + float(np.dot(y_pre, info["gy"]))
                     + cfg.lambda_phy * (l_post - l_pre))
        assert abs(reward - expected) <= 1e-9 * max(1.0, abs(expected)), (
            f"t={t}: reward {reward} != decomposition {expected}")
        assert abs(info["physical_drift"] - (l_post - l_pre)) <= 1e-9


def test_all_local_power_masked_logprob():
    """Fix: an all-local device's latent power must not change the joint
    log-prob (the env ignores it; the fraction was a pure noise gradient)."""
    cfg = Params().finalize()
    agent = PPOAgent(cfg)
    obs = np.random.default_rng(8).uniform(0, 1, cfg.obs_dim)
    MK = cfg.devices * cfg.tasks_per_slot
    base = np.zeros(cfg.act_dim)
    base[:MK] = 0.0                       # every gate closed: all devices all-local
    base[MK:2 * MK] = 0.5
    base[2 * MK:] = 0.4
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    lp1 = agent._evaluate(obs_t, torch.as_tensor(base).unsqueeze(0))[0]
    other = base.copy()
    other[2 * MK:] = 0.9                  # different latent powers, same gates
    lp2 = agent._evaluate(obs_t, torch.as_tensor(other).unsqueeze(0))[0]
    assert abs(float(lp1) - float(lp2)) < 1e-9, (
        "all-local latent power changed the log-prob")


def test_init_above_local_stability_floor():
    """Capacity-driven warm start: rho_init > rho_min, gate_init honored,
    and the fresh policy's deterministic effective offload clears the floor."""
    cfg = Params().finalize()
    d_mean = 0.5 * sum(cfg.data_size_kb) * 1024 * 8 * 1e-6
    c_mean = 0.5 * sum(cfg.comp_dens) * 1e-9
    workload = cfg.devices * cfg.tasks_per_slot * d_mean * 1e6 * c_mean
    cap_local = sum(cfg.comp_freqs[:cfg.devices]) * cfg.delta
    assert abs(cfg.rho_min - max(0.0, 1.0 - cap_local / workload)) < 1e-9
    assert cfg.rho_init == min(0.9, cfg.rho_min + 0.2)
    assert cfg.rho_init > cfg.rho_min

    agent = PPOAgent(cfg)
    env = QoSOffloadEnv(cfg)
    env.reset()
    a, _, _, lat = agent.act(env.current_obs(), deterministic=True)
    MK = cfg.devices * cfg.tasks_per_slot
    eff = (lat[:MK] * lat[MK:2 * MK]).mean()
    assert eff > cfg.rho_min, (
        f"initialized effective offload {eff:.3f} below the stability floor "
        f"{cfg.rho_min:.3f}")
    # gate init probability honored by the deterministic threshold
    # the analytic init lives in the head bias: sigmoid(bias) == gate_init
    q = float(torch.sigmoid(agent.actor.gate_head.bias[0]))
    assert abs(q - cfg.gate_init) < 1e-6


def test_physical_ledger_conservation_still_passes():
    """The physical drift term must not break the E0 conservation ledger
    (import-and-rerun of the E0 identity on a fresh env)."""
    from tests.test_e0_conservation import test_task_split_matches_offering

    test_task_split_matches_offering()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
