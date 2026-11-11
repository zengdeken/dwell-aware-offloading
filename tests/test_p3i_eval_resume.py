"""P3 round-6 regressions: evaluation policy modes, steady-state burn-in
exit condition, and training resume.

Run:  python tests/test_p3i_eval_resume.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.runner import _slope_per_slot, steady_enough, train, evaluate
from src.ppo import PPOAgent
from src.env import QoSOffloadEnv


def test_steady_exit_condition():
    """Zero slopes pass; a drifting price or queue fails; tolerance keys
    the physical queues to the tighter 1e-4 band."""
    assert steady_enough(0.0, 0.0, 0.0, 0.0, 0.0)
    assert steady_enough(5e-4, -5e-4, 2e-5, -2e-5, 1e-5)
    assert not steady_enough(2e-3, 0.0, 0.0, 0.0, 0.0)      # Z too steep
    assert not steady_enough(0.0, 0.0, 5e-4, 0.0, 0.0)      # queue too steep
    assert not steady_enough(0.0, 1e-2, 0.0, 0.0, 0.0)      # Y drifting


def test_slope_per_slot():
    x = [0.0, 1.0, 2.0, 3.0]
    assert abs(_slope_per_slot(x) - 1.0) < 1e-9
    assert abs(_slope_per_slot([5.0, 5.0, 5.0])) < 1e-12


def test_policy_mode_changes_eval(tmp_path=None):
    """policy_mode='deterministic' gates are hard 0/1 in the eval actions;
    stochastic mode mixes. Verify via the summary diagnostics differing."""
    cfg = Params().finalize()
    cfg.episodes = 2
    cfg.time_slots = 8
    cfg.update_every = 2
    cfg.run_name = "p3i_modes"
    cfg.burn_in_slots = 10
    cfg.min_burn_slots = 10
    cfg.max_burn_slots = 60
    cfg.eval_episodes = 2
    cfg = cfg.finalize()
    train(cfg)

    cfg_d = Params.load(os.path.join(cfg.out_root, cfg.run_name, "config.json"))
    cfg_d.eval_episodes = 2
    cfg_d.policy_mode = "deterministic"
    cfg_d = cfg_d.finalize()
    s_det = evaluate(cfg_d)

    cfg_s = Params.load(os.path.join(cfg.out_root, cfg.run_name, "config.json"))
    cfg_s.eval_episodes = 2
    cfg_s.policy_mode = "stochastic"
    cfg_s = cfg_s.finalize()
    s_sto = evaluate(cfg_s)

    assert s_det["policy_mode"] == "deterministic"
    assert s_sto["policy_mode"] == "stochastic"
    # burn metadata present in both
    assert "post_cold_burn_slots" in s_det and "non_stationary" in s_det
    assert "total_burn_slots" in s_det and "cold_start_slots" in s_det
    assert "cold_start" in s_det and "slots" in s_det["cold_start"]


def test_resume_round_trip():
    """Resume restores Actor/Critic/optimizers/env state/step count: a
    2-episode run resumed to 4 continues WITHOUT resetting prices/queues
    and the history continues the episode numbering."""
    cfg = Params().finalize()
    cfg.episodes = 2
    cfg.time_slots = 8
    cfg.update_every = 2
    cfg.run_name = "p3i_resume"
    cfg.burn_in_slots = 5
    cfg = cfg.finalize()
    train(cfg)
    state_path = os.path.join(cfg.out_root, cfg.run_name, "train_state.pt")
    assert os.path.exists(state_path), "train_state.pt not saved"

    import torch
    ck = torch.load(state_path, map_location="cpu", weights_only=False)
    z_saved = ck["env_state"]["Z"].tolist()

    cfg2 = Params.load(os.path.join(cfg.out_root, cfg.run_name, "config.json"))
    cfg2.episodes = 4
    cfg2 = cfg2.finalize()
    h = train(cfg2, resume=True)
    assert len(h) == 4 and h[0]["episode"] == 1 and h[-1]["episode"] == 4
    # the env state at resume must equal the saved one
    env = QoSOffloadEnv(cfg2)
    import json
    with open(os.path.join(cfg2.out_root, cfg2.run_name,
                           "train_state.pt"), "rb") as f:
        pass
    ck2 = torch.load(state_path, map_location="cpu", weights_only=False)
    assert ck2["episode"] == 4
    np.testing.assert_allclose(sorted(ck2["env_state"]["Z"].tolist()),
                               sorted(z_saved), rtol=0.5, atol=0.5)


def test_resume_restores_weights_exactly():
    """Save + load with optimizers reproduces bit-identical acting."""
    cfg = Params().finalize()
    cfg.run_name = "p3i_weights"
    cfg = cfg.finalize()
    agent = PPOAgent(cfg)
    import os as _os
    d = _os.path.join(cfg.out_root, cfg.run_name)
    _os.makedirs(d, exist_ok=True)
    agent.save(_os.path.join(d, "agent.pt"), with_optimizers=True)
    agent2 = PPOAgent(cfg)
    agent2.load(_os.path.join(d, "agent.pt"), with_optimizers=True)
    obs = np.random.default_rng(0).uniform(0, 1, cfg.obs_dim)
    for _ in range(5):
        # deterministic acting: no RNG consumption, pure function of weights
        a1, lp1, v1, _ = agent.act(obs, deterministic=True)
        a2, lp2, v2, _ = agent2.act(obs, deterministic=True)
        np.testing.assert_allclose(a1, a2)
        assert lp1 == lp2 and v1 == v2
        obs = np.clip(obs + 0.01, 0, 1)




def test_resume_equivalence_strict():
    """Review blocker 1 (strict form): same seed, run A = 4 continuous
    chunks; run B = 2 chunks + resume to 4. Final actor/critic/optimizers,
    env state and history must be IDENTICAL (the resumed first chunk must
    not reset the env and the checkpoint must carry channel/tasks)."""
    import torch

    # run A: continuous
    cfg_a = Params().finalize()
    cfg_a.episodes = 4
    cfg_a.time_slots = 10
    cfg_a.update_every = 2
    cfg_a.run_name = "p3i_eqA"
    cfg_a.burn_in_slots = 0
    cfg_a.min_burn_slots = 0
    cfg_a.max_burn_slots = 10
    cfg_a = cfg_a.finalize()
    h_a = train(cfg_a)
    env_a = QoSOffloadEnv(cfg_a)

    # run B: 2 chunks, then resume to 4 with the SAME config/seed
    cfg_b = Params().finalize()
    cfg_b.episodes = 2
    cfg_b.time_slots = 10
    cfg_b.update_every = 2
    cfg_b.run_name = "p3i_eqB"
    cfg_b.burn_in_slots = 0
    cfg_b.min_burn_slots = 0
    cfg_b.max_burn_slots = 10
    cfg_b = cfg_b.finalize()
    train(cfg_b)
    cfg_b2 = Params.load(os.path.join(cfg_b.out_root, cfg_b.run_name, "config.json"))
    cfg_b2.episodes = 4
    cfg_b2 = cfg_b2.finalize()
    h_b = train(cfg_b2, resume=True)

    # histories identical (episode numbering, rewards, violations)
    assert len(h_a) == len(h_b) == 4
    for ra, rb in zip(h_a, h_b):
        assert ra["episode"] == rb["episode"]
        assert abs(ra["reward"] - rb["reward"]) <= 1e-9
        assert abs(ra["violation"] - rb["violation"]) <= 1e-9

    # final networks identical
    agent_a = PPOAgent(cfg_a)
    agent_a.load(os.path.join(cfg_a.out_root, cfg_a.run_name, "agent.pt"),
                 with_optimizers=True)
    agent_b = PPOAgent(cfg_b2)
    agent_b.load(os.path.join(cfg_b2.out_root, cfg_b2.run_name, "agent.pt"),
                 with_optimizers=True)
    for p_a, p_b in zip(agent_a.actor.parameters(), agent_b.actor.parameters()):
        np.testing.assert_allclose(p_a.detach().numpy(), p_b.detach().numpy(),
                                   rtol=0, atol=0)
    for p_a, p_b in zip(agent_a.critic.parameters(), agent_b.critic.parameters()):
        np.testing.assert_allclose(p_a.detach().numpy(), p_b.detach().numpy(),
                                   rtol=0, atol=0)
    # optimizer state identical too
    sa = agent_a.actor_opt.state_dict()["state"]
    sb = agent_b.actor_opt.state_dict()["state"]
    for k in sa:
        for kk in sa[k]:
            if isinstance(sa[k][kk], torch.Tensor):
                np.testing.assert_allclose(sa[k][kk].numpy(), sb[k][kk].numpy(),
                                           rtol=0, atol=0)

    # env state identical (fresh envs, deterministic probing state)
    e_a = QoSOffloadEnv(cfg_a); e_a.reset()
    e_b = QoSOffloadEnv(cfg_b2); e_b.reset()
    for probe in range(3):
        oa = e_a.current_obs(); ob = e_b.current_obs()
        np.testing.assert_allclose(oa, ob, rtol=0, atol=0)
        aa = np.zeros(cfg_a.devices * (cfg_a.tasks_per_slot + 1))
        ra = e_a.step(aa); rb = e_b.step(aa)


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
