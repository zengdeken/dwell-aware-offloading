"""Post-hoc measurement of debt-recovery time T_rec from frozen training logs.

Pre-specified criterion (agreed before running, see conversation):
  T_rec(kappa) = first offset t (1-based, chunks after a contract switch) such
  that the max{Z,Y} trajectory over the 3 consecutive chunks [t, t+2] has
  range < 0.01 (raw units), with t+2 <= B.
Variant A (primary): exactly the criterion above.
Variant B (robustness): additionally requires no later chunk in the segment
  exceeds max(d[t..t+2]) + 0.01 ("enter and remain" plateau) - guards against
  firing mid-rise.
Also reports the per-segment peak offset/value for context.

Data: per-episode training history.json from the frozen server artifacts
(blocks 10/25/50 in 651ddfd, block 100 in 6ffa43e), second half of training
only (rows[len//2]:), matching the fig4 protocol.
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "server_20261001"
R651 = ART / "contract_debt_filter_651ddfd" / "results" / "block_sweep_l50"
R6 = ART / "contract_debt_filter_6ffa43e" / "results" / "longblock_joint50"
OUT = ROOT / "paper" / "data" / "trec_measurements.json"

BLOCKS = {5: R651, 10: R651, 25: R651, 50: R651, 100: R6}
SEEDS = [1234, 2234, 3234]
PLATEAU_EPS = 0.01
HALF = True  # use second half of training, matching fig_switch_dynamics


def load_rows(block, seed):
    path = BLOCKS[block] / f"lambda50_b{block}_s{seed}" / "history.json"
    return json.loads(path.read_text(encoding="utf-8"))


def segments(rows, block):
    """Yield (contract, [debt_1..debt_B]) per contract block."""
    if HALF:
        rows = rows[len(rows) // 2:]
    cur, debt = None, []
    for row in rows:
        c = row["contract"]
        if c != cur:
            if cur is not None and len(debt) == block:
                yield cur, debt
            cur, debt = c, []
        debt.append(max([float(x) for x in row["Z_final"] + row["Y_final"]]))
    if cur is not None and len(debt) == block:
        yield cur, debt


def trec_a(d):
    b = len(d)
    for t in range(1, b - 1):  # window [t-1 .. t+1] 0-based, needs t+2 <= B
        w = d[t - 1:t + 2]
        if max(w) - min(w) < PLATEAU_EPS:
            return t
    return None


def trec_b(d):
    b = len(d)
    for t in range(1, b - 1):
        w = d[t - 1:t + 2]
        if max(w) - min(w) < PLATEAU_EPS:
            rest = d[t + 2:]
            if not rest or max(rest) <= max(w) + PLATEAU_EPS:
                return t
    return None


def peak(d):
    m = max(d)
    return d.index(m) + 1, m


def mean_curve(block):
    """Per-offset mean log10(1+max{Z,Y}) across seeds & cycles (fig4 statistic)."""
    import numpy as np
    acc = defaultdict(list)
    for seed in SEEDS:
        rows = load_rows(block, seed)
        if HALF:
            rows = rows[len(rows) // 2:]
        for row in rows:
            off = (int(row["episode"]) - 1) % block + 1
            d = max([float(x) for x in row["Z_final"] + row["Y_final"]])
            acc[off].append(np.log10(1.0 + d))
    return {off: float(np.mean(v)) for off, v in sorted(acc.items())}


def med(vals):
    vals = sorted(vals)
    if not vals:
        return None
    return statistics.median(vals)


def main():
    out = {"criterion": f"first t with range(max{{Z,Y}} over chunks [t,t+2]) < {PLATEAU_EPS}; "
                        f"variant B additionally requires no later rise; second half of training",
           "per_block_contract": {}, "per_block": {}}
    for block in sorted(BLOCKS):
        per_cc = defaultdict(lambda: {"A": [], "B": [], "peak_off": [], "peak_val": []})
        for seed in SEEDS:
            rows = load_rows(block, seed)
            n_seg = 0
            for contract, debt in segments(rows, block):
                n_seg += 1
                a, b = trec_a(debt), trec_b(debt)
                p_off, p_val = peak(debt)
                per_cc[contract]["A"].append(a)
                per_cc[contract]["B"].append(b)
                per_cc[contract]["peak_off"].append(p_off)
                per_cc[contract]["peak_val"].append(p_val)
            print(f"block={block:3d} seed={seed}: {n_seg} full segments")
        for contract in sorted(per_cc):
            A, B_ = per_cc[contract]["A"], per_cc[contract]["B"]
            out["per_block_contract"][f"b{block}/{contract}"] = {
                "n_segments": len(A),
                "trec_A_median": med([x for x in A if x is not None]),
                "trec_A_all": A,
                "trec_B_median": med([x for x in B_ if x is not None]),
                "trec_B_all": B_,
                "peak_offset_median": med(per_cc[contract]["peak_off"]),
                "peak_value_median": round(med(per_cc[contract]["peak_val"]), 4),
            }
        flat_A = [x for c in per_cc.values() for x in c["A"] if x is not None]
        flat_B = [x for c in per_cc.values() for x in c["B"] if x is not None]
        out["per_block"][f"b{block}"] = {
            "trec_A_median": med(flat_A), "trec_A_min": min(flat_A) if flat_A else None,
            "trec_A_max": max(flat_A) if flat_A else None,
            "trec_B_median": med(flat_B), "trec_B_min": min(flat_B) if flat_B else None,
            "trec_B_max": max(flat_B) if flat_B else None,
        }
        mc = mean_curve(block)
        peak_off = max(mc, key=mc.get)
        out["per_block"][f"b{block}"]["mean_curve"] = {
            "peak_offset": peak_off, "peak_meanlog": round(mc[peak_off], 4),
            "offset1_meanlog": round(mc[min(mc)], 4),
            "curve": {str(k): round(v, 4) for k, v in mc.items()},
        }
        print(f"  block={block}: A median={med(flat_A)} range=[{min(flat_A) if flat_A else '-'},"
              f"{max(flat_A) if flat_A else '-'}]  B median={med(flat_B)}"
              f"  mean-curve peak@{peak_off} ({mc[peak_off]:.4f})")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
