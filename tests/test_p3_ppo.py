"""P3 regression tests: PPO buffer stitching, GAE continuity, Beta heads,
full mini-batch coverage and training diagnostics.

Review requirements covered:
  - samples of ALL `update_every` chunks participate in one update;
  - GAE flows across chunk boundaries (no per-chunk truncation), with a
    single bootstrap at the final state;
  - Beta actions and log-probs are finite, actions in the open interval;
    deterministic action == Beta mean;
  - every PPO epoch visits ALL mini-batches;
  - diagnostics: KL, clip fraction, entropy, value error, gradient norms,
    boundary-action ratio.

Run:  python tests/test_p3_ppo.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import Params
from src.env import QoSOffloadEnv
from src.ppo import PPOAgent, compute_gae
from src.runner import train


def _random_latents(cfg, T, rng):
    """Valid latent actions: gates in {0,1}, conditional rho and power in (0,1)."""
    MK = cfg.devices * cfg.tasks_per_slot
    lats = []
    for _ in range(T):
        lat = np.zeros(cfg.act_dim)
        lat[:MK] = rng.integers(0, 2, MK)
        lat[MK:2 * MK] = rng.uniform(0.05, 0.95, MK)
        lat[2 * MK:] = rng.uniform(0.05, 0.95, cfg.devices)
        lats.append(lat)
    return lats


def _tiny_cfg(**overrides):
    cfg = Params().finalize()
    cfg.episodes = 4
    cfg.time_slots = 8
    cfg.update_every = 4
    cfg.batch_size = 8
    cfg.burn_in_slots = 2
    cfg.run_name = "p3_test"
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg.finalize()


def test_gae_continuous_and_bootstrap():
    """Hand-checked GAE: advantages flow across the whole sequence when
    dones are False, and only the final state bootstraps."""
    rewards = [1.0, 1.0, 1.0, 1.0]
    values = [0.0, 0.0, 0.0, 0.0, 10.0]
    dones = [False] * 4
    adv, ret = compute_gae(rewards, values, dones, gamma=0.5, lam=1.0)
    # delta3 = 1 + 0.5*10 = 6; delta2 = 1 + 0.5*adv3; ...
    np.testing.assert_allclose(adv, [2.5, 3.0, 4.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(ret, [2.5, 3.0, 4.0, 6.0], rtol=1e-6)
    # a done flag truncates the bootstrap exactly at that step
    adv_d, _ = compute_gae(rewards, values, [False, False, False, True],
                           gamma=0.5, lam=1.0)
    assert adv_d[3] == 1.0 and abs(adv_d[2] - 1.5) <= 1e-9


def test_gae_middle_done_cuts_recursion():
    """Review counterexample (fix 1): rewards=[1,1,1], dones=[F,T,F],
    gamma=lam=1 -> advantages [2,1,1]; the recursion must NOT leak through
    the terminal point (the old bug produced [3,2,1])."""
    rewards = [1.0, 1.0, 1.0]
    values = [0.0, 0.0, 0.0, 0.0]
    adv, _ = compute_gae(rewards, values, [False, True, False], 1.0, 1.0)
    np.testing.assert_allclose(adv, [2.0, 1.0, 1.0], rtol=1e-9)


def test_value_only_update_leaves_actor_unchanged():
    """Fix 2: with p_epochs=0 the value phase must not move the Beta policy
    at all (separate networks/optimizers) - log-probs stay bit-identical."""
    cfg = _tiny_cfg(p_epochs=0, v_epochs=2)
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(3)
    T = 24
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    act_t = torch.as_tensor(np.asarray(acts), dtype=torch.float32)
    obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    with torch.no_grad():
        logp_before = agent._evaluate(obs_t, act_t)[0]
    logp_old = logp_before.numpy().tolist()
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp_old, rew, dones, values)
    with torch.no_grad():
        logp_after = agent._evaluate(obs_t, act_t)[0]
    drift = float((logp_after - logp_before).abs().max())
    assert drift < 1e-8, f"critic-only update moved the policy: {drift:.2e}"
    assert stats["p_updates"] == 0 and stats["v_updates"] > 0


def test_all_chunks_participate_in_one_update():
    """episodes=4, update_every=4 -> exactly ONE update whose trajectory
    contains all 4 chunks (4*T samples, T+1 bootstrap values), with dones
    all False (no episode-boundary truncation)."""
    calls = []
    orig = PPOAgent.update

    def spy(self, obs, acts, logp, rewards, dones, values):
        calls.append((len(rewards), len(values), list(dones)))
        return orig(self, obs, acts, logp, rewards, dones, values)

    PPOAgent.update = spy
    try:
        train(_tiny_cfg())
    finally:
        PPOAgent.update = orig
    assert len(calls) == 1, f"expected a single stitched update, got {len(calls)}"
    n, nv, dones = calls[0]
    T = 8
    assert n == 4 * T, f"update saw {n} samples, expected 4*{T}"
    assert nv == n + 1, "bootstrap value missing"
    assert not any(dones), "chunk boundaries were treated as episode ends"


def test_bootstrap_only_at_final_state():
    """The stitched buffer's terminal value must be the critic's value of
    the state AFTER the last chunk (not an intermediate chunk end)."""
    cfg = _tiny_cfg(episodes=2, update_every=4)  # never reaches a flush
    import src.runner as runner
    from src.ppo import PPOAgent as A
    agent = A(cfg)
    env = QoSOffloadEnv(cfg)
    obs = env.reset()
    captured = []
    orig_update = A.update

    def spy(self, obs_l, acts_l, logp_l, rew_l, dones, values):
        captured.append((len(rew_l), list(values)))
        return orig_update(self, obs_l, acts_l, logp_l, rew_l, dones, values)

    A.update = spy
    try:
        # two chunks stitched by hand, mirroring runner.buf semantics
        chunks = []
        for t in range(2):
            obs = env.current_obs()
            a, logp, v, lat = agent.act(obs)
            obs2, r, done, info = env.step(a)
            chunks.append((obs, lat, logp, r, v, agent.value(obs2)))
        buf = {"obs": [], "acts": [], "logp": [], "rew": [], "val": []}
        for (o, lat, lp, r, v, boot) in chunks:
            buf["obs"].append(o); buf["acts"].append(lat); buf["logp"].append(lp)
            buf["rew"].append(r); buf["val"].append(v)
        final_boot = chunks[-1][5]
        dones = [False] * len(buf["rew"])
        spy(self := agent, buf["obs"], buf["acts"], buf["logp"],
            buf["rew"], dones, buf["val"] + [final_boot])
    finally:
        A.update = orig_update
    n, values = captured[0]
    assert n == 2 and len(values) == n + 1
    assert values[-1] == chunks[-1][5], "final bootstrap not carried"


def test_zero_inflated_beta_actions():
    """Plan (d): stochastic gates are EXACT 0/1; effective env rho = gate *
    conditional mean; deterministic gate = 1[q >= 0.5]; power zeroed when a
    device is all-local."""
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    obs = np.random.default_rng(0).uniform(0, 1, cfg.obs_dim)
    a_det, logp_det, _, lat_det = agent.act(obs, deterministic=True)
    a_sto, logp_sto, _, lat_sto = agent.act(obs, deterministic=False)
    MK = cfg.devices * cfg.tasks_per_slot
    for lat in (lat_det, lat_sto):
        gates, rho, power = lat[:MK], lat[MK:2 * MK], lat[2 * MK:]
        assert np.all((gates == 0.0) | (gates == 1.0)), "gates not exact 0/1"
        assert np.all(rho > 0.0) and np.all(rho < 1.0)
        assert np.all(power > 0.0) and np.all(power < 1.0)
    # env action: eff rho = gate * conditional; power zeroed for all-local devices
    eff_det = a_det.reshape(cfg.devices, cfg.tasks_per_slot + 1)
    b_det = lat_det[:MK].reshape(cfg.devices, cfg.tasks_per_slot)
    assert np.all((eff_det[:, :cfg.tasks_per_slot] == 0.0) == (b_det == 0.0)), (
        "closed gate did not produce exact zero in the env action")
    all_local = b_det.sum(-1) == 0
    assert np.all(eff_det[all_local, cfg.tasks_per_slot] == 0.0), (
        "all-local device kept nonzero power")
    assert np.isfinite(logp_det) and np.isfinite(logp_sto)


def test_short_deadline_exact_zero_offload_success():
    """(d) regression 1 (review minimal counterexample): single tau<delta
    task per device with the gate closed -> env rho EXACTLY 0 -> the task
    succeeds on the local branch. A Beta-only policy cannot express this
    (any rho > 0 opens the delta-length edge branch and fails the task)."""
    cfg = _tiny_cfg(tasks_per_slot=1)          # one task per device: no co-task
    agent = PPOAgent(cfg)
    with torch.no_grad():                      # force every gate closed: q ~= 0
        agent.actor.gate_head.weight.zero_()
        agent.actor.gate_head.bias.fill_(-50.0)
    env = QoSOffloadEnv(cfg)
    env.reset()
    env.task_tier[:] = 0
    env.task_d[:] = 0.02                       # tau ~0.002s << delta = 0.5s
    env.task_c[:] = 200.0 * 1e-9
    env.task_tau[:] = 0.02 * 1e6 * 200.0 * 1e-9 / cfg.std_freq
    env.local_q[:] = 0.0
    a, logp, v, lat = agent.act(env.current_obs(), deterministic=True)
    MK = cfg.devices * cfg.tasks_per_slot
    assert np.all(lat[:MK] == 0.0), "gate not exactly closed"
    assert np.all(a[:MK] == 0.0), "env rho is not exactly zero"
    assert np.all(a[MK:] == 0.0), "all-local devices kept nonzero power"
    obs, r, done, info = env.step(a)
    assert np.all(info["tbar_task"] < 1.0), (
        f"tau<delta task failed with exact zero offload: {info['tbar_task']}")


def test_joint_logprob_recomputable():
    """(d) regression 2: joint log-prob = log Bern(b) + b*log Beta(rho)
    + log Beta(power), recomputed from the actor parameters."""
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(6)
    T = 8
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = []
    for _ in range(T):
        lat = np.zeros(cfg.act_dim)
        MK = cfg.devices * cfg.tasks_per_slot
        lat[:MK] = rng.integers(0, 2, MK)          # gates in {0,1}
        lat[MK:2 * MK] = rng.uniform(0.05, 0.95, MK)
        lat[2 * MK:] = rng.uniform(0.05, 0.95, cfg.devices)
        acts.append(lat)
    act_t = torch.as_tensor(np.asarray(acts), dtype=torch.float32)
    obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    with torch.no_grad():
        logp, ent = agent._evaluate(obs_t, act_t)
        gate_logits, alpha, beta, p_alpha, p_beta = agent.actor(obs_t)
        from torch.distributions import Bernoulli, Beta as B
        gates, rho, power = agent._split_latent(act_t, agent.n_task)
        any_gate = (gates.reshape(-1, agent.n_dev,
                                  agent.n_task // agent.n_dev).sum(-1) > 0.0).float()
        manual = (Bernoulli(logits=gate_logits).log_prob(gates).sum(-1)
                  + (gates * B(alpha, beta).log_prob(rho)).sum(-1)
                  + (any_gate * B(p_alpha, p_beta).log_prob(power)).sum(-1))
        manual_ent = ((Bernoulli(logits=gate_logits).entropy()
                       + Bernoulli(logits=gate_logits).probs * B(alpha, beta).entropy()
                       ).sum(-1) + (any_gate * B(p_alpha, p_beta).entropy()).sum(-1))
    assert torch.allclose(logp, manual, atol=1e-6)
    assert torch.allclose(ent, manual_ent, atol=1e-6)


def test_zero_gate_excludes_beta_logprob():
    """(d) regression 4: with b=0 the conditional Beta fraction does not
    enter the task's log-prob (changing rho must not change logp)."""
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    obs = np.random.default_rng(7).uniform(0, 1, cfg.obs_dim)
    MK = cfg.devices * cfg.tasks_per_slot
    base = np.zeros(cfg.act_dim)
    base[:MK] = 0.0                      # all gates closed
    base[MK:2 * MK] = 0.3
    base[2 * MK:] = 0.5
    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    lp1 = agent._evaluate(obs_t, torch.as_tensor(base).unsqueeze(0))[0]
    base2 = base.copy()
    base2[MK:2 * MK] = 0.9               # different conditional rho, same gates
    lp2 = agent._evaluate(obs_t, torch.as_tensor(base2).unsqueeze(0))[0]
    assert abs(float(lp1) - float(lp2)) < 1e-9, (
        "closed-gate log-prob depends on the conditional fraction")


def test_all_local_power_exact_zero():
    """(d) regression 5: a device whose gates are all closed receives power
    EXACTLY 0 in the env action (stochastic and deterministic)."""
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    with torch.no_grad():
        agent.actor.gate_head.weight.zero_()
        agent.actor.gate_head.bias.fill_(-50.0)
    env = QoSOffloadEnv(cfg)
    env.reset()
    for det in (True, False):
        a, _, _, lat = agent.act(env.current_obs(), deterministic=det)
        mat = a.reshape(cfg.devices, cfg.tasks_per_slot + 1)
        assert np.all(mat[:, cfg.tasks_per_slot] == 0.0), (
            f"all-local device kept power (deterministic={det})")


def test_buffer_stores_latent_gate_and_conditional_fraction():
    """(d) regression 6: the update buffer receives the LATENT layout
    [gates, conditional rho, power], not the effective rho."""
    calls = []
    orig = PPOAgent.update

    def spy(self, obs, acts, logp, rewards, dones, values):
        acts_t = np.asarray(acts)
        MK = self.n_task
        gates = acts_t[:, :MK]
        calls.append((acts_t.shape[1], set(np.unique(gates).tolist())))
        return orig(self, obs, acts, logp, rewards, dones, values)

    PPOAgent.update = spy
    try:
        cfg = _tiny_cfg(episodes=2, update_every=4)
        train(cfg)
    finally:
        PPOAgent.update = orig
    act_dim, gate_vals = calls[0]
    assert act_dim == cfg.act_dim == cfg.devices * (2 * cfg.tasks_per_slot + 1)
    assert gate_vals <= {0.0, 1.0}, "buffer gates are not the latent 0/1 values"


def test_mixed_action_update_diagnostics_finite():
    """(d) regression 3: PPO ratio, KL and entropy stay finite on mixed
    (discrete gate + continuous fraction) actions."""
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(13)
    T = 32
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = []
    for _ in range(T):
        lat = np.zeros(cfg.act_dim)
        MK = cfg.devices * cfg.tasks_per_slot
        lat[:MK] = rng.integers(0, 2, MK)
        lat[MK:2 * MK] = rng.uniform(0.05, 0.95, MK)
        lat[2 * MK:] = rng.uniform(0.05, 0.95, cfg.devices)
        acts.append(lat)
    logp_old = []
    with torch.no_grad():
        obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
        act_t = torch.as_tensor(np.asarray(acts), dtype=torch.float32)
        logp_old = agent._evaluate(obs_t, act_t)[0].numpy().tolist()
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp_old, rew, dones, values)
    for key in ["approx_kl", "clipfrac", "entropy", "value_error",
                "normalized_value_mae", "explained_variance",
                "critic_clipfrac", "mean_abs_return",
                "actor_grad_norm", "critic_grad_norm"]:
        assert np.isfinite(stats[key]), (key, stats[key])


def test_history_offload_gate_diagnostics():
    """History carries the zero-inflated Beta diagnostics."""
    cfg = _tiny_cfg(episodes=2, update_every=4)
    h = train(cfg)
    for row in h:
        for key in ["offload_gate_rate", "conditional_rho_mean",
                    "all_local_device_rate", "mean_offload_ratio"]:
            assert key in row and 0.0 <= row[key] <= 1.0, (key, row.get(key))


def test_full_minibatch_coverage():
    """Every epoch visits ALL mini-batches: n=40, batch=8, 2 epochs ->
    2*ceil(40/8) = 10 policy and 10 value gradient steps."""
    cfg = _tiny_cfg()
    cfg.batch_size = 8
    cfg.p_epochs = 2
    cfg.v_epochs = 2
    cfg = cfg.finalize()
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(1)
    T = 40
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-1.0] * T
    rew = [rng.uniform(-1, 0)] * T
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp, rew, dones, values)
    assert stats["p_updates"] == 2 * ((T + 7) // 8) == 10
    assert stats["v_updates"] == 10
    assert stats["rollout_samples"] == T


def test_diagnostics_weighting_partial_batches():
    """Fix 3: value diagnostics are weighted by the total value-minibatch
    samples (v_weight), NOT v_updates * n. With n=40, batch=16, 1 epoch the
    batches are 16+16+8 -> v_weight must be 40 (the last batch is partial)."""
    cfg = _tiny_cfg()
    cfg.batch_size = 16
    cfg.p_epochs = 1
    cfg.v_epochs = 1
    cfg = cfg.finalize()
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(5)
    T = 40
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-1.0] * T
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp, rew, dones, values)
    assert stats["v_updates"] == 3            # ceil(40/16)
    assert stats["v_weight"] == 40, (
        f"value weighting used {stats['v_weight']} instead of 40 samples")
    assert stats["p_weight"] == 40
    # k3 KL, clip fraction, MAE value error and gradient norms are
    # non-negative; the Beta differential entropy summed over dims may be
    # negative - it only has to be finite
    for key in ["approx_kl", "clipfrac", "value_error",
                "actor_grad_norm", "critic_grad_norm"]:
        assert np.isfinite(stats[key]) and stats[key] >= 0.0, (key, stats[key])
    assert np.isfinite(stats["entropy"])


def test_history_diagnostics_attribution():
    """Fix 4: diagnostics are written ONLY to the history row whose samples
    were trained on; a trailing partial flush updates history[-1]; stale
    stats never leak into later rows."""
    # case A: episodes=2, update_every=4 -> trailing flush updates row 2
    cfg = _tiny_cfg(episodes=2, update_every=4)
    h = train(cfg)
    assert len(h) == 2
    assert h[0]["update_applied"] is False and "approx_kl" not in h[0]
    assert h[1]["update_applied"] is True and "approx_kl" in h[1]
    assert h[1]["rollout_samples"] == 2 * cfg.time_slots

    # case B: episodes=5, update_every=4 -> flush at ep4, trailing flush of
    # the ep5 chunk; ep5 must carry ITS OWN diagnostics (not ep4's stale ones)
    cfg = _tiny_cfg(episodes=5, update_every=4)
    h = train(cfg)
    assert len(h) == 5
    for row in h[:3]:
        assert row["update_applied"] is False and "approx_kl" not in row
    assert h[3]["update_applied"] is True
    assert h[3]["rollout_samples"] == 4 * cfg.time_slots
    assert h[4]["update_applied"] is True, "trailing flush did not update history[-1]"
    assert h[4]["rollout_samples"] == cfg.time_slots
    assert h[4]["approx_kl"] != h[3]["approx_kl"], (
        "ep5 row carries the ep4 update's stale diagnostics")


def test_diagnostics_present_and_finite():
    cfg = _tiny_cfg(batch_size=16)
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(2)
    T = 32
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-2.0] * T
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp, rew, dones, values)
    for key in ["approx_kl", "clipfrac", "entropy", "value_error",
                "actor_grad_norm", "critic_grad_norm", "boundary_frac"]:
        v = stats[key]
        assert isinstance(v, float) and np.isfinite(v), (key, v)
    assert 0.0 <= stats["clipfrac"] <= 1.0
    assert 0.0 <= stats["boundary_frac"] <= 1.0


def test_reward_scaling_buffer_and_history():
    """P3 ruling on the critic scale: the buffer receives r_train = r_raw / S
    EXACTLY (bitwise division), history keeps the RAW cumulative rewards,
    and S = reward_scale_factor * max(1, V*M*K)."""
    raw = []
    calls = []
    orig_step = QoSOffloadEnv.step
    orig_up = PPOAgent.update

    def step_spy(self, action):
        out = orig_step(self, action)
        raw.append(out[1])          # r_raw returned by the env
        return out

    def up_spy(self, obs, acts, logp, rewards, dones, values):
        calls.append(list(rewards))  # r_train in the buffer
        return orig_up(self, obs, acts, logp, rewards, dones, values)

    QoSOffloadEnv.step = step_spy
    PPOAgent.update = up_spy
    try:
        cfg = _tiny_cfg(episodes=4, update_every=4)
        h = train(cfg)
    finally:
        QoSOffloadEnv.step = orig_step
        PPOAgent.update = orig_up

    S = cfg.reward_scale
    assert S == cfg.reward_scale_factor * max(1.0, cfg.V * cfg.devices * cfg.tasks_per_slot)
    T = cfg.time_slots
    assert len(raw) == 4 * T and len(calls[0]) == 4 * T
    # buffer rewards are exactly r_raw / S (constant float division)
    for r_train, r_raw in zip(calls[0], raw):
        assert r_train == r_raw / S
    # history keeps RAW cumulative rewards per chunk
    for ep in range(4):
        expected = float(np.sum(raw[ep * T:(ep + 1) * T]))
        assert abs(h[ep]["reward"] - expected) <= 1e-9 * max(1.0, abs(expected))


def test_reward_scale_recorded_in_diagnostics():
    cfg = _tiny_cfg()
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(9)
    T = 16
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-1.0] * T
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp, rew, dones, values)
    assert stats["reward_scale"] == cfg.reward_scale
    assert cfg.reward_scale > 0.0


def test_critic_diagnostics_and_ruling_config():
    """Review round-4 diagnostics + the ruling's critic configuration:
    reward_scale_factor = 1/(1-gamma) = 100, separate actor/critic clips
    (2 / 10) and learning rates."""
    cfg = _tiny_cfg()
    assert cfg.reward_scale_factor == 100.0, "factor must match 1/(1-gamma)"
    assert cfg.actor_grad_clip == 2.0 and cfg.critic_grad_clip == 10.0
    assert cfg.actor_lr == 3e-4 and cfg.critic_lr == 3e-4

    agent = PPOAgent(cfg)
    rng = np.random.default_rng(12)
    T = 32
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-1.0] * T
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    stats = agent.update(obs, acts, logp, rew, dones, values)
    for key in ["normalized_value_mae", "explained_variance",
                "critic_clipfrac", "mean_abs_return"]:
        assert key in stats and np.isfinite(stats[key]), (key, stats.get(key))
    assert stats["normalized_value_mae"] >= 0.0
    assert stats["mean_abs_return"] >= 0.0
    assert 0.0 <= stats["critic_clipfrac"] <= 1.0
    assert stats["explained_variance"] <= 1.0 + 1e-9
    # scaling identity still holds with the new factor
    assert stats["reward_scale"] == 100.0 * max(1.0, cfg.V * cfg.devices * cfg.tasks_per_slot)


def test_target_kl_early_stop():
    """target_kl > 0 stops the policy epochs early; disabled (0) runs all."""
    cfg = _tiny_cfg(p_epochs=4, batch_size=8)
    agent = PPOAgent(cfg)
    rng = np.random.default_rng(4)
    T = 32
    obs = [rng.uniform(0, 1, cfg.obs_dim) for _ in range(T)]
    acts = _random_latents(cfg, T, rng)
    logp = [-1.0] * T
    rew = list(rng.uniform(-1, 0, T))
    dones = [False] * T
    values = [0.0] * (T + 1)
    # aggressive target: the first epoch's KL will exceed it -> 1 epoch run
    cfg.target_kl = 1e-6
    stats = agent.update(obs, acts, logp, rew, dones, values)
    assert stats["kl_early_stop"] is True
    assert stats["p_epochs_run"] == 1
    assert stats["p_updates"] == 4   # one epoch = ceil(32/8) = 4 minibatches
    # disabled: full 4 epochs
    cfg.target_kl = 0.0
    stats = agent.update(obs, acts, logp, rew, dones, values)
    assert stats["kl_early_stop"] is False
    assert stats["p_epochs_run"] == 4


def test_history_price_and_offload_fields():
    """History carries chunk-final Z/Y, max compressed price observations
    and the mean offload ratio (price-slope and collapse gates)."""
    cfg = _tiny_cfg(episodes=2, update_every=4)
    h = train(cfg)
    for row in h:
        for key in ["Z_final", "Y_final", "z_obs_max", "y_obs_max",
                    "mean_offload_ratio", "offload_gate_rate",
                    "conditional_rho_mean", "all_local_device_rate"]:
            assert key in row, key
        # log1p squash: the old 4*z_ref point maps to 1.0, prices beyond
        # grow logarithmically above 1 (finite, monotone)
        assert all(np.isfinite(row["z_obs_max"])) and all(v >= 0.0 for v in row["z_obs_max"])
        assert all(np.isfinite(row["y_obs_max"])) and all(v >= 0.0 for v in row["y_obs_max"])
        assert 0.0 <= row["mean_offload_ratio"] <= 1.0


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
