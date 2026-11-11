"""Rapid-switching schedule and contract debt-bank tests."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.filter_switching_probe import CONTRACT_NAMES, cycle_order, switch_contract
from src.config import Params
from src.env import QoSOffloadEnv


def test_cycle_order_is_balanced_and_reproducible():
    a = cycle_order(3, 2345)
    b = cycle_order(3, 2345)
    assert a == b
    assert sorted(a) == sorted(CONTRACT_NAMES)


def test_switch_contract_restores_debt_without_resetting_physics():
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    env.reset()
    env.local_q[:] = 3.0
    env.Z[:] = [1.0, 2.0]
    bank = {}
    switch_contract(env, "K0_base", "K2_tight_eta", bank)
    assert np.allclose(env.local_q, 3.0)
    assert np.allclose(env.Z, 0.0)
    env.Z[:] = [7.0, 8.0]
    switch_contract(env, "K2_tight_eta", "K0_base", bank)
    assert np.allclose(env.local_q, 3.0)
    assert np.allclose(env.Z, [1.0, 2.0])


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
