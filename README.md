# Dwell-Aware Block Training for Contract-Conditioned Offloading

Reference implementation and frozen evaluation records for the manuscript

> **Dwell-Aware Block Training: Fixing Silent Contract Violations in
> DRL-Based Edge Offloading**
>
> Submitted to *ICT Express* (Elsevier/KICS); under review.

A single contract-conditioned PPO policy serves every quality-of-service tier
of a wireless edge node. This repository contains the environment, the
training protocol, all baselines, the test suite, and the per-run evaluation
records behind every number in the manuscript.

## The problem in one paragraph

When each QoS contract is trained for one episode at a time and all state is
reset between episodes, the virtual debt queues that encode the contracts
never mature. The policy learns only the cold-start transient: physical queues
look stable, but strict contracts collapse at evaluation although the model,
reward, and optimizer are unchanged. **Dwell-aware block training** keeps the
learner fixed and changes only the schedule — each contract persists for a
block of `B` consecutive episodes, state evolves across episode boundaries
inside the block, and state resets plus GAE truncation happen only at switch
boundaries.

## Install

```bash
pip install -r requirements.txt      # torch>=2.0, numpy>=1.23, matplotlib>=3.6
```

CPU is sufficient for the smoke test; a GPU shortens the full sweeps.

## Quick start

```bash
# unit tests
python -m pytest tests -q

# short protocol check (a few minutes on CPU)
python scripts/joint_fixed_baseline.py --lambda_f 50 --smoke --contract_block_episodes 5

# the main comparison at the calibrated operating point
python scripts/joint_fixed_baseline.py --lambda_f 50 --contract_block_episodes 50 --seed 1234
```

## Layout

```
src/
  config.py              all parameters (dataclass; finalize() derives the rest)
  env.py                 three-stage MEC environment: queues, dual edge pools,
                         virtual debt queues, contracts, observation
  ppo.py                 zero-inflated Beta actor + independent critic (PPO)
  runner.py              rollout / evaluation loop
  eval_metrics.py        contract compliance (FullStrict) accounting
  baselines.py           greedy / DPP reference controllers
  dpp_controller.py      drift-plus-penalty controller
  contract_debt_filter.py   penalty-free filter variant (probe path)
  theory.py              analytic helpers used by the tests
scripts/
  joint_fixed_baseline.py       main protocol; --contract_block_episodes B,
                                --gae_cut_each_episode for the credit control,
                                --devices/--edge_freq/--total_bandwidth for the
                                operating-point perturbations
  pid_lagrangian_baseline.py    adaptive-penalty baseline (PID-Lagrangian)
  gradsurgery_baseline.py       gradient-surgery baseline (PCGrad)
  run_train.py, run_eval.py, run_sweep.py, run_calibration.py
  measure_trec.py               post-switch excursion length from frozen logs
  eval_unseen_contracts.py      zero-shot evaluation on K4/K5
  driver_*.sh, run_hsweep.sh    batch drivers for the reported sweeps
tests/                   unit and regression tests (physics, PPO, eval accounting)
summary/                 CSV tables, recomputed from eval_records/
eval_records/            per-run evaluation records, one JSON per run
```

## Frozen records

`eval_records/` holds the per-run `joint_eval.json` files, grouped by
experiment:

| directory | experiment |
|---|---|
| `main_sweep/` | dwell sweep `B` = 1, 2, 5, 10, 25, 50 at the calibrated point |
| `b1_multiseed/` | the two extra seeds that complete the `B = 1` endpoint |
| `controls_epcut/` | credit-horizon control and the `B` = 3, 4 boundary points |
| `cross_bh/` | `(B, H)` crossing at fixed slot budget |
| `hsweep/` | episode-length sweep at `B = 1` (`H` = 200, 400, 800) |
| `baseline_pid/`, `baseline_pcgrad/` | adaptive-penalty and gradient-surgery baselines |
| `dpp_probe/` | non-learning drift-plus-penalty controller, probed on K0, K2, K3 with three evaluation seeds each (9 runs) |
| `percontract_retuned/` | per-contract retuned baseline: one model and penalty scan per contract (12 runs) |
| `capacity_fe21/` | second operating point, edge capacity cut 12.5% |
| `scaleout_M6/` | third operating point, 1.5x scale-out at matched per-device load |
| `scaleout_M6_dev/` | M=6 device-count exploration (not used in the paper) |
| `base_B20/` | `B = 20` at the calibrated point |
| `longblock/` | long-block reference points |
| `generalization/` | zero-shot evaluation on the unseen contracts K4 and K5 |

Each record is one `(seed, contract)` evaluation: cost, time-averaged
violation, per-tier completion and normalised delay, the two constraint
margins, and the `FullStrict` / `FullStrict-valid` flags. `summary/` contains
the aggregated tables that the paper's tables are built from; every row can be
reproduced from the records with the aggregation in `scripts/make_figures.py`
and the definitions in `src/eval_metrics.py`.

## Definitions

- **violation** — time-averaged sum of positive residuals
  `sum_p ([g_eta,p]^+ + [g_T,p]^+)`, the same quantity the penalty prices.
- **cost** — long-run average of weighted normalised energy and service fee.
- **FullStrict** — every protected tier meets its completion floor and delay
  ceiling simultaneously.
- **FullStrict-valid** — `FullStrict` plus the stationarity slope test.
- **dwell `B`** — consecutive episodes one contract persists before a switch.

## Operating points

| point | devices | edge capacity | spectrum | note |
|---|---|---|---|---|
| calibrated | 4 | 24 Gcycles/s | 10 MHz | main results |
| tight capacity | 4 | 21 Gcycles/s | 10 MHz | 12.5% capacity cut |
| scale-out | 6 | 36 Gcycles/s | 15 MHz | matched per-device load |

Each device keeps 2.50 MHz and the same capacity-to-load ratio at all three
points, so the scale-out changes system size alone.

## Reproducing the headline numbers

The dwell sweep at the calibrated point (`summary/dwell_sweep.csv`):

| `B` | FullStrict | cost | min completion margin |
|---|---|---|---|
| 1 | 0/12 | 3.289 | -0.275 |
| 2 | 0/12 | 4.558 | -0.247 |
| 5 | 12/12 | 3.735 | +5.8e-5 |
| 10 | 12/12 | 3.660 | +0.0345 |
| 25 | 12/12 | 3.456 | +0.0544 |
| 50 | 12/12 | 3.415 | +0.0589 |

A full sweep takes hours per seed on CPU. The frozen records let you
re-derive every table without retraining:

```bash
python scripts/make_figures.py          # rebuilds the summary tables from records
```

## License

MIT — see `LICENSE`.

## Citation

If you use this code, please cite the manuscript:

```bibtex
@unpublished{zeng2026dwell,
  title  = {Dwell-Aware Block Training for Contract-Conditioned Offloading
            in Multi-Tier Wireless Edge Networks},
  author = {Zeng, Deken and Li, Hailong and Shen, Xieyang and Luo, Mei
            and Liu, Honggeng},
  note   = {Manuscript submitted to ICT Express},
  year   = {2026}
}
```

The `journal` field will be filled in once the manuscript is accepted for
publication.
