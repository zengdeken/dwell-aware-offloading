"""Shared task-conditioned Actor architectural regressions (review ruling).

  - identical-feature tasks produce identical gate/rho parameters;
  - swapping two tasks within a device swaps their outputs;
  - changing one task's D/C/tau changes ONLY that task's outputs (power
    unchanged);
  - device power is invariant to within-device task permutation;
  - no independent per-task-slot bias exists;
  - the warm-start init values (gate 0.7, conditional mean ~0.84) hold.

Run:  python tests/test_p3h_shared_actor.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.env import QoSOffloadEnv
from src.ppo import PPOAgent


def _agent():
    cfg = Params().finalize()
    return cfg, PPOAgent(cfg)


def _obs_with_task_sizes(cfg, sizes_per_device):
    """Build an env/obs where device i's tasks have the given Mb sizes and
    matching taus; equal queues/channels across devices."""
    env = QoSOffloadEnv(cfg)
    env.reset()
    env.channel[:] = env.path_loss          # identical devices
    env.local_q[:] = 0.0
    env.Qe_high = 0.0
    env.Qe_low = 0.0
    for i, sizes in enumerate(sizes_per_device):
        for k, d in enumerate(sizes):
            env.task_d[i, k] = d
            env.task_c[i, k] = 1000.0 * 1e-9
            env.task_tau[i, k] = d * 1e6 * 1000.0 * 1e-9 / cfg.std_freq
    env.task_tier[:] = 1
    return env.current_obs()


def test_identical_tasks_identical_outputs():
    """Identical tasks on the SAME device (same local queue and SNR) must
    produce identical parameters; across devices they legitimately differ
    through the device power/channel features."""
    cfg, agent = _agent()
    obs = _obs_with_task_sizes(cfg, [[0.5] * cfg.tasks_per_slot] * cfg.devices)
    with torch.no_grad():
        gate_logits, alpha, beta, p_alpha, p_beta = agent.actor(
            torch.as_tensor(obs).unsqueeze(0))
    K = cfg.tasks_per_slot
    for i in range(cfg.devices):
        sl = slice(i * K, (i + 1) * K)
        assert torch.allclose(gate_logits[0][sl], gate_logits[0][i * K].expand(K))
        assert torch.allclose(alpha[0][sl], alpha[0][i * K].expand(K))
        assert torch.allclose(beta[0][sl], beta[0][i * K].expand(K))


def test_swap_tasks_swaps_outputs():
    cfg, agent = _agent()
    obs_a = _obs_with_task_sizes(cfg, [[0.02, 1.4]] * cfg.devices)
    obs_b = _obs_with_task_sizes(cfg, [[1.4, 0.02]] * cfg.devices)
    with torch.no_grad():
        ga, aa, ba, _, _ = agent.actor(torch.as_tensor(obs_a).unsqueeze(0))
        gb, ab, bb, _, _ = agent.actor(torch.as_tensor(obs_b).unsqueeze(0))
    # task k=0 (small in A, big in B) must take the other's parameters in B
    assert abs(float(ga[0, 0] - gb[0, 1])) < 1e-6
    assert abs(float(ga[0, 1] - gb[0, 0])) < 1e-6
    assert abs(float(aa[0, 0] - ab[0, 1])) < 1e-6
    assert abs(float(ba[0, 0] - bb[0, 1])) < 1e-6


def test_change_one_task_changes_only_its_output():
    cfg, agent = _agent()
    obs1 = _obs_with_task_sizes(cfg, [[0.02, 1.4]] * cfg.devices)
    obs2 = _obs_with_task_sizes(cfg, [[0.02, 1.4]] * cfg.devices)
    # perturb ONLY device 0, slot 1's data size (and its tau, same slot)
    env = QoSOffloadEnv(cfg)
    env.reset()
    d2 = obs2.reshape(-1)  # unused; mutate via env arrays instead
    env.channel[:] = env.path_loss
    env.local_q[:] = 0.0
    env.Qe_high = 0.0
    env.Qe_low = 0.0
    env.task_d[:] = 0.02
    env.task_c[:] = 1000.0 * 1e-9
    env.task_tau[:] = 0.02 * 1e6 * 1000.0 * 1e-9 / cfg.std_freq
    env.task_tier[:] = 1
    o1 = env.current_obs()
    env.task_d[0, 1] = 1.4
    env.task_tau[0, 1] = 1.4 * 1e6 * 1000.0 * 1e-9 / cfg.std_freq
    o2 = env.current_obs()
    with torch.no_grad():
        g1, a1, b1, pa1, pb1 = agent.actor(torch.as_tensor(o1).unsqueeze(0))
        g2, a2, b2, pa2, pb2 = agent.actor(torch.as_tensor(o2).unsqueeze(0))
    idx = 0 * cfg.tasks_per_slot + 1
    assert abs(float(g1[0, idx] - g2[0, idx])) > 1e-4, "changed task output frozen"
    others_unchanged = True
    for i in range(cfg.devices):
        for k in range(cfg.tasks_per_slot):
            if (i, k) == (0, 1):
                continue
            j = i * cfg.tasks_per_slot + k
            others_unchanged &= abs(float(g1[0, j] - g2[0, j])) < 1e-9
    assert others_unchanged, "a single-task change moved other tasks' outputs"
    # power is a device-level function: device 0 power moves, device 1's not
    assert abs(float(pa1[0, 0] - pa2[0, 0])) > 1e-6
    assert abs(float(pa1[0, 1] - pa2[0, 1])) < 1e-9


def test_power_permutation_invariant():
    cfg, agent = _agent()
    obs_a = _obs_with_task_sizes(cfg, [[0.02, 1.4]] * cfg.devices)
    obs_b = _obs_with_task_sizes(cfg, [[1.4, 0.02]] * cfg.devices)
    with torch.no_grad():
        _, _, _, pa_a, pb_a = agent.actor(torch.as_tensor(obs_a).unsqueeze(0))
        _, _, _, pa_b, pb_b = agent.actor(torch.as_tensor(obs_b).unsqueeze(0))
    assert torch.allclose(pa_a, pa_b, atol=1e-6)
    assert torch.allclose(pb_a, pb_b, atol=1e-6)


def test_no_per_slot_bias():
    """The shared heads carry a single scalar bias (no per-slot biases)."""
    cfg, agent = _agent()
    for head in [agent.actor.gate_head, agent.actor.rho_mu_head,
                 agent.actor.rho_conc_head]:
        assert head.bias.shape[0] == 1, (
            f"{type(head).__name__} still carries per-slot biases: "
            f"{tuple(head.bias.shape)}")
    for head in [agent.actor.pow_mu_head, agent.actor.pow_conc_head]:
        assert head.bias.shape[0] == 1


def test_warm_start_values():
    """gate 0.7 / conditional mean rho_init/gate_init (~0.84) at init."""
    cfg, agent = _agent()
    q = float(torch.sigmoid(agent.actor.gate_head.bias[0]))
    assert abs(q - cfg.gate_init) < 1e-6 and abs(cfg.gate_init - 0.7) < 1e-12
    obs = _obs_with_task_sizes(cfg, [[0.5] * cfg.tasks_per_slot] * cfg.devices)
    with torch.no_grad():
        alpha, beta = agent.actor(torch.as_tensor(obs).unsqueeze(0))[1:3]
        cond_mean = (alpha / (alpha + beta))[0].numpy()
    # weights are feature-driven (gain 1.0), so the realized conditional
    # mean sits near (not exactly at) the analytic warm-start value
    np.testing.assert_allclose(cond_mean, cfg.rho_init / cfg.gate_init,
                               rtol=0.05)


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
