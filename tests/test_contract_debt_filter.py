"""Contract-debt filter state and action regressions."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.contract_debt_filter import ContractDebtFilter
from src.env import QoSOffloadEnv
from src.ppo import PPOAgent


def _tiny():
    cfg = Params().finalize()
    cfg.devices = 2
    cfg.tasks_per_slot = 1
    cfg.trans_powers = cfg.trans_powers[:2]
    cfg.path_loss = cfg.path_loss[:2]
    cfg.comp_freqs = cfg.comp_freqs[:2]
    return cfg.finalize()


def _state_equal(left, right):
    for key in ("channel", "task_d", "task_c", "task_tau", "task_tier",
                "local_q", "Z", "Y", "last_eta", "last_tbar"):
        np.testing.assert_allclose(left[key], right[key])
    assert left["Qe_high"] == right["Qe_high"]
    assert left["Qe_low"] == right["Qe_low"]


def test_filter_restores_environment_state():
    cfg = _tiny()
    env = QoSOffloadEnv(cfg)
    env.reset()
    agent = PPOAgent(cfg)
    controller = ContractDebtFilter(
        env, agent, horizon=2, scenarios=2, candidate_count=6)
    before = env.state_dict()
    action = controller.act()
    after = env.state_dict()
    _state_equal(before, after)
    assert action.shape == (cfg.devices * (cfg.tasks_per_slot + 1),)
    assert np.all((action >= 0.0) & (action <= 1.0))


def test_filter_telemetry_is_finite():
    cfg = _tiny()
    env = QoSOffloadEnv(cfg)
    env.reset()
    controller = ContractDebtFilter(
        env, PPOAgent(cfg), horizon=2, scenarios=2, candidate_count=6)
    env.step(controller.act())
    summary = controller.summary()
    assert summary["steps"] == 1
    assert 0.0 <= summary["fallback_rate"] <= 1.0
    assert np.isfinite(summary["risk_mean"])
    assert summary["solve_time_p95_ms"] > 0.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
