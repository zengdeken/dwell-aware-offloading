"""DPP coordinates must match the environment's interleaved action layout."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.dpp_controller import DPPCoordinateController
from src.env import QoSOffloadEnv


def test_dpp_warm_start_layout():
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    env.reset()
    ctrl = DPPCoordinateController(env, rounds=0)
    matrix = ctrl.last.reshape(cfg.devices, cfg.tasks_per_slot + 1)
    expected_rho = min(ctrl.rho_grid, key=lambda x: abs(x - cfg.rho_init))
    assert np.allclose(matrix[:, :cfg.tasks_per_slot], expected_rho)
    assert np.allclose(matrix[:, -1], 0.5)


def test_nonuniform_coordinates_decode_correctly():
    cfg = Params().finalize()
    env = QoSOffloadEnv(cfg)
    action = np.array([
        0.10, 0.20, 0.30,
        0.40, 0.50, 0.60,
        0.70, 0.80, 0.90,
        1.00, 0.00, 0.25,
    ])
    rho, power = env._decode_action(action)
    assert np.allclose(rho, [[0.1, 0.2], [0.4, 0.5],
                             [0.7, 0.8], [1.0, 0.0]])
    assert np.allclose(power, [0.3, 0.6, 0.9, 0.25])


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
