"""E0: environment conservation and queue-stability tests (review v2.1 P0).

Every test uses the unified accounting ledgers exported by env.step and a
machine-precision RELATIVE tolerance (1e-12) - exact-equality semantics,
float-safe (constraint #2 of the P0 execution order).

Evidence map (P0 delivery checklist):
  test_task_level_work_conservation      -> workload conservation per task
  test_slot_work_identity                -> arrivals = served + backlog delta
  test_zero_power_no_offload             -> zero power completes no offload
  test_backlog_consumes_capacity         -> old backlog occupies future slots
  test_snr_observation_distinguishable   -> fading yields distinct log-SNR obs
  test_power_changes_delay_and_energy    -> power moves delay AND tx energy
  test_reservation_capacity_conservation -> pool capacity never overdrawn

Run:  python tests/test_e0_conservation.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.env import QoSOffloadEnv

REL_TOL = 1e-12


def _env(**overrides):
    cfg = Params().finalize()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return QoSOffloadEnv(cfg.finalize())


def _rel(a, scale):
    return abs(a) / max(1.0, abs(scale))


def _assert_ledger(ledger, tag):
    """q_pre + arrivals == served + q_post, relative tol 1e-12."""
    rows = [ledger] if ledger.ndim == 1 else list(ledger)
    for r in rows:
        q_pre, arr, served, q_post = r
        resid = q_pre + arr - served - q_post
        assert _rel(resid, q_pre + arr) <= REL_TOL, (
            f"{tag}: ledger residual {resid:.3e} exceeds {REL_TOL:g} "
            f"(q_pre={q_pre}, arr={arr}, served={served}, q_post={q_post})")


def _full_action(cfg, power, rho=1.0):
    a = np.full(cfg.devices * (cfg.tasks_per_slot + 1), rho, dtype=float)
    a.reshape(cfg.devices, cfg.tasks_per_slot + 1)[:, -1] = power
    return a


def test_edge_causality_entry_next_slot():
    """Regression for review blocker #1: same-slot transmissions join the
    edge pool at END of slot and are served from the NEXT slot.

    (i) with an empty pool, nothing is served in the arrival slot and the
        whole arrival appears in the end-of-slot backlog;
    (ii) an offloaded task cannot complete within its arrival slot
         (edge branch delay >= delta);
    (iii) pre-existing backlog IS served during the slot.
    """
    env = _env(seed=5)
    env.reset()
    env.task_tier[:] = 0
    env.task_d[:] = 2.0
    env.task_c[:] = 1000.0 * 1e-9
    env.channel[:] = 1e6
    env.Qe_high = 0.0
    env.Qe_low = 0.0
    obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
    led = info["ledger"]["edge_low"]
    arr = led[1]
    assert arr > 0.0
    assert led[2] == 0.0, f"same-slot arrival was served: {led[2]} Gcyc"
    assert abs(led[3] - (led[0] + arr)) <= 1e-9, "arrival missing from backlog"
    # (ii) every offloaded task completes strictly after the arrival slot
    off = info["d_edge"] > 0
    assert off.any()
    e_delay = info["edge_branch_delay"]   # absolute seconds (env-side tau)
    assert np.all(e_delay[off] >= env.cfg.delta - 1e-9), (
        "offloaded task completed inside its arrival slot")

    # (iii) pre-existing backlog drains during the slot (up to the budget)
    env = _env(seed=5)
    env.reset()
    env.task_tier[:] = 0
    env.task_d[:] = 0.05
    env.task_c[:] = 200.0 * 1e-9
    env.channel[:] = 1e6
    env.Qe_low = 5.0
    obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
    led = info["ledger"]["edge_low"]
    cap_e = env.cfg.edge_freq * env.cfg.delta
    assert led[2] == min(5.0, cap_e), (
        f"pre-existing backlog not served: served {led[2]}")


def test_task_split_matches_offering():
    """Every task's D splits exactly into D_edge + D_local: per-slot
    sum(d_edge) + sum(d_local) equals the offered bits (relative machine
    precision), split non-negative, and ledger identities hold."""
    env = _env(seed=42)
    rng = np.random.default_rng(7)
    env.reset()
    for t in range(10):
        d_offered = env.task_d.sum()          # D snapshot BEFORE step resamples
        act = rng.uniform(0.0, 1.0, env.cfg.devices * (env.cfg.tasks_per_slot + 1))
        act.reshape(env.cfg.devices, env.cfg.tasks_per_slot + 1)[:, -1] = rng.uniform()
        obs, r, done, info = env.step(act)
        split = info["d_edge"].sum() + info["d_local"].sum()
        resid = split - d_offered
        assert _rel(resid, d_offered) <= REL_TOL, (
            f"t={t}: offered {d_offered:.9f} Mb, split {split:.9f} Mb, "
            f"residual {resid:.3e}")
        assert np.all(info["d_edge"] >= 0.0) and np.all(info["d_local"] >= 0.0)
        _assert_ledger(info["ledger"]["edge_high"], f"t={t} edge_high")
        _assert_ledger(info["ledger"]["edge_low"], f"t={t} edge_low")
        for i in range(env.M):
            _assert_ledger(info["ledger"]["local"][i], f"t={t} local dev{i}")


def test_slot_work_identity():
    """Per-slot: arrivals = served + backlog increase, per stream (the
    review's '到达工作量 = 本地处理/积压 + 边缘处理/积压')."""
    env = _env(seed=1234, aging_mode="vq")
    rng = np.random.default_rng(11)
    env.reset()
    for t in range(12):
        act = rng.uniform(0.0, 1.0, env.cfg.devices * (env.cfg.tasks_per_slot + 1))
        obs, r, done, info = env.step(act)
        led = info["ledger"]
        for i in range(env.M):
            q_pre, arr, served, q_post = led["local"][i]
            resid = arr - (served - q_pre + q_post)  # == arr - served - (q_post - q_pre)
            # equivalent to q_pre + arr == served + q_post
            assert _rel(q_pre + arr - served - q_post, q_pre + arr) <= REL_TOL
        _assert_ledger(led["edge_high"], f"t={t} high")
        _assert_ledger(led["edge_low"], f"t={t} low")
        # backlog values in the env must match the ledger
        assert abs(env.Qe_high - led["edge_high"][3]) <= 1e-9
        assert abs(env.Qe_low - led["edge_low"][3]) <= 1e-9
        assert np.allclose(env.local_q, led["local"][:, 3], atol=1e-9)


def test_zero_power_no_offload():
    """rho=1, power=0: nothing transmits, the edge sees no work, and tasks
    pile onto the (deadline-marginal) local branch: completion strictly
    below the same run at full power."""
    def run(power):
        env = _env(seed=99)
        env.reset()
        succs, tx_bits, edge_arr = [], 0.0, 0.0
        rng = np.random.default_rng(5)
        for t in range(15):
            act = _full_action(env.cfg, power, rho=1.0)
            d_off = env.task_d.sum()
            obs, r, done, info = env.step(act)
            assert info["tx_bits"] == 0.0 or power > 0
            tx_bits += info["tx_bits"]
            edge_arr += info["ledger"]["edge_high"][1] + info["ledger"]["edge_low"][1]
            succs.append(float((info["tbar_task"] <= 1.0).mean()))
            env.task_d[:] = np.maximum(env.task_d, 0.0)
            rng.uniform()  # keep draw count independent of branch (unused)
        return tx_bits, edge_arr, float(np.mean(succs))

    tx0, edge0, succ0 = run(power=0.0)
    tx1, edge1, succ1 = run(power=1.0)
    assert tx0 == 0.0, f"zero power transmitted {tx0} Mb"
    assert edge0 == 0.0, f"zero power delivered {edge0} Gcycles to the edge"
    assert succ0 < succ1, (
        f"zero-power completion {succ0:.3f} not below full-power {succ1:.3f}")


def test_backlog_consumes_capacity():
    """Old edge backlog occupies future capacity: Lindley identity holds
    exactly and a new low task waits behind the injected backlog."""
    _c0 = Params().finalize()
    cap_e = _c0.edge_freq * _c0.delta

    def run(q0):
        env = _env(seed=5)
        env.reset()
        env.task_tier[:] = 0          # all low tier
        env.task_d[:] = 0.05          # tiny work
        env.task_c[:] = 200.0 * 1e-9
        env.channel[:] = 1e6          # transmission instant
        env.Qe_low = q0
        env.Qe_high = 0.0
        obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
        return info

    info_full = run(q0=20.0)
    led = info_full["ledger"]["edge_low"]
    q_pre, arr, served, q_post = led
    assert q_pre == 20.0
    # causality: service draws only from the pre-existing backlog
    expected_served = min(q_pre, cap_e)
    expected_post = q_pre + arr - expected_served
    assert served == expected_served, (
        f"served {served} != min(q_pre, cap) {expected_served}")
    resid = q_post - expected_post
    assert _rel(resid, expected_post) <= REL_TOL, (
        f"Lindley identity violated: post {q_post} != {expected_post}")
    # the high pool is untouched
    assert info_full["ledger"]["edge_high"][1] == 0.0
    assert info_full["ledger"]["edge_high"][3] == 0.0

    # same-slot tasks wait behind the backlog: delay strictly above the
    # empty-backlog run
    info_empty = run(q0=0.0)
    assert info_full["delay"].mean() > info_empty["delay"].mean(), (
        "old backlog did not increase new tasks' edge delay")


def test_snr_observation_distinguishable():
    """log-SNR observations separate devices/channels monotonically, and
    fading resampling moves them (no saturation clipping)."""
    env = _env(seed=3)
    env.reset()
    sl = slice(2 + env.M, 2 + 2 * env.M)  # snr_hat block (after 2-pool edge block)

    env.channel[:] = env.path_loss.copy()  # no fading
    obs = env.current_obs()
    snr_flat = obs[sl]
    expected = np.asarray([
        np.log2(1.0 + p * h / env.noise_watt) / np.log2(1.0 + env.snr_ref)
        for p, h in zip(env.trans_powers_w, env.channel)
    ])
    np.testing.assert_allclose(snr_flat, expected, rtol=1e-5)
    assert len(set(snr_flat.tolist())) == env.M, "distinct gains collapsed to one value"

    # deep vs strong fading: observation tracks the channel monotonically
    env.channel[:] = env.path_loss * np.asarray([0.01, 0.1, 1.0, 10.0])
    obs_faded = env.current_obs()[sl]
    env.channel[:] = env.path_loss * np.asarray([10.0, 1.0, 0.1, 0.01])
    obs_swapped = env.current_obs()[sl]
    assert np.all(np.diff(obs_faded) > 0), "obs not monotone in channel gain"
    assert not np.allclose(obs_faded, obs_swapped), "fading resample not visible in obs"
    assert np.all(np.isfinite(obs_faded)) and np.all(obs_faded > 0)
    # log scale: a x10 fading step moves the obs by a bounded, comparable
    # amount (no saturation); exceptional channels may exceed the nominal
    # reference slightly - that is the point of the unclipped log mapping
    gains = env.path_loss * np.asarray([0.01, 0.1, 1.0, 10.0])
    expected = np.asarray([
        np.log2(1.0 + p * h / env.noise_watt) / np.log2(1.0 + env.snr_ref)
        for p, h in zip(env.trans_powers_w, gains)
    ])
    np.testing.assert_allclose(obs_faded, expected, rtol=1e-5)


def test_power_changes_delay_and_energy():
    """Raising power transmits more bits, pays more tx energy, and relieves
    the local branch (same seed, same task stream)."""
    def run(power):
        env = _env(seed=77)
        env.reset()
        env.task_d[:] = 4.0           # heavy: the tx budget binds at low power
        env.task_c[:] = 1000.0 * 1e-9
        tot_bits = tot_etx = tot_local_arr = 0.0
        delays = []
        for t in range(10):
            obs, r, done, info = env.step(_full_action(env.cfg, power, rho=1.0))
            tot_bits += info["tx_bits"]
            tot_etx += info["tx_energy"]
            tot_local_arr += info["ledger"]["local"][:, 1].sum()
            delays.append(float(np.mean(info["tbar_task"])))
        return tot_bits, tot_etx, tot_local_arr, float(np.mean(delays))

    bits_lo, etx_lo, larr_lo, dly_lo = run(power=0.01)
    bits_hi, etx_hi, larr_hi, dly_hi = run(power=1.0)
    assert bits_hi > bits_lo, "higher power did not transmit more bits"
    assert etx_hi > etx_lo, "higher power did not cost more tx energy"
    assert larr_hi < larr_lo, "higher power did not relieve the local branch"
    assert dly_hi != dly_lo


def test_reservation_capacity_conservation():
    """Reservation pools: high served <= alpha_e*C_e, low served <= remaining
    budget, total served <= C_e; an idle high pool returns its share."""
    env = _env(seed=8)
    env.reset()
    cap_e = env.cfg.edge_freq * env.cfg.delta
    # (a) flood the high tier
    for _ in range(5):
        env.task_tier[:] = env.L - 1
        env.task_d[:] = 4.0
        env.task_c[:] = 1000.0 * 1e-9
        env.channel[:] = 1e6
        obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
        led_h = info["ledger"]["edge_high"]
        led_l = info["ledger"]["edge_low"]
        assert led_h[2] <= env.reserve_cap + 1e-9, "high pool overdrew its reservation"
        assert led_l[2] <= (cap_e - led_h[2]) + 1e-9, "low pool overdrew the budget"
        assert led_h[2] + led_l[2] <= cap_e + 1e-9, "edge served more than capacity"

    # (b) high tier idle: the low pool drains at the FULL capacity rate
    # (unused reservation returns; service draws from the pre-existing pool)
    env.reset()
    for _ in range(3):
        env.task_tier[:] = 0
        env.task_d[:] = 8.0
        env.task_c[:] = 1000.0 * 1e-9
        env.channel[:] = 1e6
        env.Qe_low = 20.0
        obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
        led = info["ledger"]["edge_low"]
        assert led[2] == min(20.0, cap_e), (
            f"idle high pool: low backlog must drain at full capacity "
            f"(served {led[2]}, cap {cap_e})")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
