import json, sys
cands = [("8", "0.3", "1.5", "a"), ("20", "1", "4", "b")]
best, bv = None, 1e18
for kp, ki, kd, tag in cands:
    f = (f"results/pid_lagrangian/pid50_kp{kp}_ki{ki}_kd{kd}"
         f"_b1_s1234_tune{tag}/joint_eval.json")
    try:
        rows = json.load(open(f))
    except FileNotFoundError:
        print(f"warn: {f} not found", file=sys.stderr)
        continue
    v = sum(r["violation"] for r in rows) / len(rows)
    print(f"tune{tag}: mean violation {v:.4f}", file=sys.stderr)
    if v < bv:
        best, bv = (kp, ki, kd), v
if best is None:
    best = ("20", "1", "4")   # 兜底：选 violation 较低的 tune-b 增益
print(best[0], best[1], best[2])
