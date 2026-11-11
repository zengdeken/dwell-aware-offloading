"""Joint-contract schedule and reset semantics."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.joint_fixed_baseline import (
    apply_contract,
    contract_block_for_episode,
    contract_for_episode,
)
from src.config import Params
from src.env import QoSOffloadEnv
from src.eval_metrics import CONTRACTS


def test_schedule_is_balanced_and_reproducible():
    a = [contract_for_episode(i, 1234) for i in range(1, 41)]
    b = [contract_for_episode(i, 1234) for i in range(1, 41)]
    assert a == b
    assert all(a.count(name) == 10 for name in CONTRACTS)


def test_single_contract_schedule():
    rows = [contract_for_episode(i, 9999, ["K2_tight_eta"])
            for i in range(1, 11)]
    assert rows == ["K2_tight_eta"] * 10


def test_long_block_schedule_and_boundaries():
    rows = [contract_block_for_episode(
        i, 1234, ["K0_base", "K2_tight_eta"], block_episodes=2)
        for i in range(1, 9)]
    assert rows[0][0] == rows[1][0]
    assert rows[2][0] == rows[3][0]
    assert rows[0][0] != rows[2][0]
    assert [r[1:] for r in rows[:4]] == [
        (True, False), (False, True),
        (True, False), (False, True),
    ]


def test_contract_switch_and_reset():
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    env.reset()
    env.local_q[:] = 3.0
    env.Z[:] = 2.0
    apply_contract(env, "K3_tight_dly")
    assert np.allclose(env.t_max, CONTRACTS["K3_tight_dly"]["t_max"])
    env.reset()
    assert np.allclose(env.local_q, 0.0)
    assert np.allclose(env.Z, 0.0)


def test_contract_state_bank_restores_queue_state():
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    apply_contract(env, "K0_base")
    env.reset()
    env.Z[:] = [1.0, 2.0]
    k0_state = env.state_dict()

    apply_contract(env, "K2_tight_eta")
    env.reset()
    env.Z[:] = [7.0, 8.0]
    k2_state = env.state_dict()

    env.load_state_dict(k0_state)
    apply_contract(env, "K0_base")
    assert np.allclose(env.Z, [1.0, 2.0])
    assert np.allclose(env.eta_min, CONTRACTS["K0_base"]["eta_min"])

    env.load_state_dict(k2_state)
    apply_contract(env, "K2_tight_eta")
    assert np.allclose(env.Z, [7.0, 8.0])
    assert np.allclose(env.eta_min, CONTRACTS["K2_tight_eta"]["eta_min"])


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
