"""Recompute the summary tables from the frozen per-run evaluation records.

Reads every JSON file under eval_records/<experiment>/ and writes the CSV
tables in summary/. No training is involved: this is the exact aggregation the
paper's tables use, so anyone can verify a reported number from the records.

Usage:
    python scripts/make_figures.py
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVALS = os.path.join(ROOT, "eval_records")
SUMMARY = os.path.join(ROOT, "summary")


def load_group(name):
    """Return {run_name: [records]} for one experiment directory."""
    d = os.path.join(EVALS, name)
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as fh:
            out[fn[:-5]] = json.load(fh)
    return out


def agg(records):
    n = len(records)
    costs = [r["cost"] for r in records]
    viols = [r["violation"] for r in records]
    ef = [min(r["eta_margin"]) for r in records if r.get("eta_margin")]
    df = [min(r["delay_margin"]) for r in records if r.get("delay_margin")]
    return dict(
        records=n,
        seeds=len({r["seed"] for r in records}),
        valid=sum(bool(r.get("valid_full_contract_met", False)) for r in records),
        stationary=sum(bool(r.get("contract_stationary", False)) for r in records),
        cost_mean=st.mean(costs),
        cost_std=(st.pstdev(costs) if n > 1 else 0.0),
        violation_mean=st.mean(viols),
        violation_std=(st.pstdev(viols) if n > 1 else 0.0),
        min_eta_margin=min(ef) if ef else float("nan"),
        min_delay_margin=min(df) if df else float("nan"),
    )


def block_of(run_name):
    """Extract the dwell value from a run name such as lambda50_b5_s1234."""
    return int(run_name.split("_b", 1)[1].split("_", 1)[0])


def write_csv(name, header, rows):
    os.makedirs(SUMMARY, exist_ok=True)
    path = os.path.join(SUMMARY, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")
    print("wrote summary/%s (%d rows)" % (name, len(rows)))


def dwell_table(groups, out_name):
    """Aggregate one sweep across seeds, per dwell value."""
    by_block = defaultdict(list)
    for g in groups:
        for run, recs in load_group(g).items():
            by_block[block_of(run)].extend(recs)
    rows = []
    for b in sorted(by_block):
        a = agg(by_block[b])
        rows.append([b, a["records"], a["seeds"],
                     round(a["valid"] / a["records"], 4),
                     round(a["stationary"] / a["records"], 4),
                     a["cost_mean"], a["cost_std"],
                     a["violation_mean"], a["violation_std"],
                     a["min_eta_margin"], a["min_delay_margin"]])
    write_csv(out_name,
              ["block", "records", "seeds", "valid_rate", "stationary_rate",
               "cost_mean", "cost_std", "violation_mean", "violation_std",
               "min_eta_margin", "min_delay_margin"], rows)


def per_run_table(groups, out_name):
    rows = []
    for g in groups:
        for run, recs in sorted(load_group(g).items()):
            a = agg(recs)
            rows.append(["%s/%s" % (g, run), a["records"],
                         round(a["valid"] / a["records"], 4),
                         round(a["cost_mean"], 6), round(a["violation_mean"], 6),
                         a["valid"], a["records"]])
    write_csv(out_name,
              ["run", "records", "valid_rate", "cost_mean", "violation_mean",
               "fullstrict_valid", "contracts_total"], rows)


def generalization_table():
    by_contract = defaultdict(list)
    for run, recs in load_group("generalization").items():
        for r in recs:
            by_contract[r["contract"]].append(r)
    rows = []
    for c in sorted(by_contract):
        a = agg(by_contract[c])
        rows.append([c, "unseen", a["records"], a["valid"],
                     a["cost_mean"], a["cost_std"],
                     a["min_eta_margin"], a["min_delay_margin"]])
    if rows:
        write_csv("generalization_unseen.csv",
                  ["contract", "split", "records", "valid", "cost_mean",
                   "cost_std", "min_eta_margin", "min_delay_margin"], rows)


def main():
    # B = 1 is completed by the two extra seeds in b1_multiseed/
    dwell_table(["main_sweep", "b1_multiseed"], "dwell_sweep.csv")
    dwell_table(["capacity_fe21"], "capacity_fe21.csv")
    dwell_table(["scaleout_M6"], "scaleout_M6.csv")
    per_run_table(["hsweep", "baseline_pid", "baseline_pcgrad", "controls_epcut"],
                  "baselines_and_controls.csv")
    per_run_table(["cross_bh"], "cross_block_episode.csv")
    generalization_table()


if __name__ == "__main__":
    main()
