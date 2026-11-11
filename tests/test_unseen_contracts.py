"""Pre-registered unseen-contract definitions."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.eval_unseen_contracts import UNSEEN_CONTRACTS


def test_unseen_contracts_are_greedy_witness_feasible():
    greedy_eta = [0.446, 0.644]
    greedy_delay = [1.721, 1.332]
    for spec in UNSEEN_CONTRACTS.values():
        assert all(x < y for x, y in zip(spec["eta_min"], greedy_eta))
        assert all(x > y for x, y in zip(spec["t_max"], greedy_delay))


def test_tight_contract_is_stricter_than_interpolation():
    mid = UNSEEN_CONTRACTS["K4_interp_mixed"]
    tight = UNSEEN_CONTRACTS["K5_tight_mixed"]
    assert all(x > y for x, y in zip(tight["eta_min"], mid["eta_min"]))
    assert all(x < y for x, y in zip(tight["t_max"], mid["t_max"]))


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
