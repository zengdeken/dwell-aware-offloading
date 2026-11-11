"""FullStrict unit and frozen-evidence golden regressions."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval_metrics import contract_metrics, metrics_for_record


def _frozen_root():
    """Optional golden-data root; the regression skips cleanly when absent.

    Point VQ_FROZEN_DATA at a directory holding e8_transfer/e8_results.json and
    dpp_probe/ to enable the golden count regression. Without it the semantic
    tests still run.
    """
    configured = os.environ.get("VQ_FROZEN_DATA")
    if configured:
        return configured
    workspace = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(workspace, "eval_records", "golden")


def test_metric_semantics():
    m = contract_metrics([0.40, 0.56], [1.9, 1.7],
                         [0.38, 0.55], [2.0, 1.75], True)
    assert m["completion_met"] and m["delay_met"]
    assert m["full_contract_met"] and m["valid_full_contract_met"]

    m = contract_metrics([0.40, 0.56], [2.01, 1.7],
                         [0.38, 0.55], [2.0, 1.75], True)
    assert m["completion_met"] and not m["delay_met"]
    assert not m["full_contract_met"]
    assert m["delay_margin"][0] < 0.0


def test_unknown_stationarity_never_passes_valid():
    m = contract_metrics([0.40, 0.56], [1.9, 1.7],
                         [0.38, 0.55], [2.0, 1.75], None)
    assert m["full_contract_met"]
    assert not m["stationarity_known"]
    assert not m["valid_full_contract_met"]


def test_frozen_golden_counts():
    root = _frozen_root()
    e8_path = os.path.join(root, "e8_transfer", "e8_results.json")
    dpp_dir = os.path.join(root, "dpp_probe")
    if not os.path.exists(e8_path):
        print("SKIP frozen golden data not available")
        return

    with open(e8_path, encoding="utf-8") as f:
        e8 = json.load(f)
    b_rows = [r for r in e8 if r.get("strategy") == "B_retuned"]
    assert len(b_rows) == 12
    assert sum(metrics_for_record(r, r["contract"])[
        "valid_full_contract_met"] for r in b_rows) == 12

    dpp = []
    for name in os.listdir(dpp_dir):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(dpp_dir, name), encoding="utf-8") as f:
            dpp.append(json.load(f))
    assert len(dpp) == 9
    assert sum(metrics_for_record(r, r["contract"])[
        "valid_full_contract_met"] for r in dpp) == 1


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
