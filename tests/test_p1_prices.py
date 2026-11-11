"""P1 regression tests: virtual-queue price semantics and observations.

Covers the review's P1 list:
  - dual-pool backlogs in the observation (A/B counterexample fixed);
  - signed residuals: prices can fall when a tier over-satisfies;
  - reward uses PRE-update prices (what the agent observed);
  - contract block in the observation (E8 basis);
  - guaranteed pool rates in the departure estimate (env == greedy);
  - greedy's own edge service time at the pool rate;
  - reserve_alpha < 1 enforced;
  - violation metric stays non-negative under signed residuals.

Run:  python tests/test_p1_prices.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Params
from src.env import QoSOffloadEnv
from src.baselines import greedy_action


def _env(**overrides):
    cfg = Params().finalize()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return QoSOffloadEnv(cfg.finalize())


def _full_action(cfg, power=1.0, rho=1.0):
    a = np.full(cfg.devices * (cfg.tasks_per_slot + 1), rho, dtype=float)
    a.reshape(cfg.devices, cfg.tasks_per_slot + 1)[:, -1] = power
    return a


def test_dual_pool_observation():
    """Review's A/B counterexample: same total backlog, different pools ->
    different observations (aggregate edge_q as sole state was not Markov)."""
    def state(qh, ql):
        env = _env(seed=1)
        env.reset()
        env.Qe_high, env.Qe_low = qh, ql
        return env.current_obs().copy()

    a = state(10.0, 0.0)
    b = state(0.0, 10.0)
    assert not np.allclose(a, b), "pool split not visible in the observation"
    assert a[0] == 10.0 / _env().q_scale and a[1] == 0.0
    assert b[0] == 0.0 and b[1] == 10.0 / _env().q_scale


def test_signed_residual_price_falls():
    """Over-satisfaction (eta=1 > eta_min) drives Z down; sustained
    violation drives it up; Z never goes negative."""
    env = _env(seed=2)
    env.reset()
    env.task_tier[:] = 0          # only protected tier 0 present
    env.Z[0] = 1.0
    env.Y[0] = 1.0
    # met slot: tiny local work
    for _ in range(5):
        env.task_d[:] = 0.02
        env.task_c[:] = 200.0 * 1e-9
        env.task_tier[:] = 0
        env.local_q[:] = 0.0
        env.step(np.zeros(env.cfg.devices * (env.cfg.tasks_per_slot + 1)))     # rho=0: all local, fast
    assert env.Z[0] < 1.0, "price did not fall on over-satisfaction"
    assert env.Z[0] >= 0.0
    # violating slot: heavy work, deadline blown
    z = env.Z[0]
    env.task_d[:] = 4.0
    env.task_c[:] = 1500.0 * 1e-9
    env.step(np.zeros(env.cfg.devices * (env.cfg.tasks_per_slot + 1)))
    assert env.Z[0] > z, "price did not rise on violation"


def test_reward_uses_pre_update_prices():
    """reward == -(V*cost + Z_pre.gz + Y_pre.gy + lambda_phy*dLphy) with the
    prices the agent observed before the queue update."""
    env = _env(seed=3, reward_mode="vq")
    env.reset()
    rng = np.random.default_rng(0)
    for t in range(10):
        z_pre = env.Z.copy()
        y_pre = env.Y.copy()
        l_pre = env.physical_lyapunov(env.local_q.copy(), env.Qe_high, env.Qe_low)
        act = rng.uniform(0.0, 1.0, env.cfg.devices * (env.cfg.tasks_per_slot + 1))
        obs, reward, done, info = env.step(act)
        led = info["ledger"]
        l_post = env.physical_lyapunov(led["local"][:, 3], led["edge_high"][3],
                                       led["edge_low"][3])
        expected = -(env.cfg.V * info["cost"]
                     + float(np.dot(z_pre, info["gz"]))
                     + float(np.dot(y_pre, info["gy"]))
                     + env.cfg.lambda_phy * (l_post - l_pre))
        assert abs(reward - expected) <= 1e-9 * max(1.0, abs(expected)), (
            f"t={t}: reward {reward} != pre-update price form {expected}")


def test_contract_block_in_observation():
    """Changing the contract changes the observation (floors block and
    residual block), keeping contracts decodable for zero-shot transfer."""
    def obs_with(eta_min):
        env = _env(seed=4)
        env.eta_min[:] = np.asarray(eta_min, dtype=float)
        env.reset()
        env.task_tier[:] = 0
        env.task_d[:] = 1.0
        env.task_c[:] = 1000.0 * 1e-9
        obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
        return env.current_obs()

    n = 2
    # pools(2) + local(M) + snr(M) + 3 task blocks(M*K) + onehot(M*K*L)
    # + Z(n) + Y(n) + eta(L) + tbar(L) = 68 for the default config
    base = 2 + 2 * 4 + (3 + 3) * 4 * 2 + 2 + 2 + 3 + 3
    assert base == 68
    a = obs_with([0.6, 0.6])
    b = obs_with([0.9, 0.9])
    floors_a = a[base: base + n]
    floors_b = b[base: base + n]
    assert np.allclose(floors_a, [0.6, 0.6]) and np.allclose(floors_b, [0.9, 0.9])
    # residual block reflects the different floor for the same performance
    assert not np.allclose(a[base + 3 * n: base + 4 * n],
                           b[base + 3 * n: base + 4 * n])


def test_guaranteed_rate_departure_estimate():
    """Env departure estimate uses the guaranteed pool rate
    mu_low = (1-alpha)*fe for same-slot arrivals, NOT the dynamic budget."""
    alpha, delta = 0.3, 0.5
    fe = Params().finalize().edge_freq
    env = _env(seed=6, reserve_alpha=alpha, edge_freq=fe)
    env.reset()
    mu_low_expected = (1.0 - alpha) * fe
    env.task_tier[:] = 0
    w = 1.0   # Gcycles per task: 2 Mb * 1e6 * 500e-9 = 1.0
    env.task_d[:] = 2.0
    env.task_c[:] = 500.0 * 1e-9
    env.channel[:] = 1e6
    env.Qe_low = 0.0
    obs, r, done, info = env.step(_full_action(env.cfg, 1.0))
    off = info["d_edge"] > 0
    assert off.any()
    # every offloaded task: delta + cumulative pool work / mu_low, computed
    # from the ledger arrivals
    arr = info["ledger"]["edge_low"][1]
    first_delay = info["edge_branch_delay"][np.where(off)]
    assert abs(first_delay.min() - (delta + (0.0 + w) / mu_low_expected)) <= 1e-9, (
        f"departure {first_delay.min()} != delta + w/mu_guaranteed "
        f"({delta} + {w}/{mu_low_expected})")
    assert arr > 0


def test_greedy_pool_rate_service_time():
    """Greedy must rate the edge branch with the pool service rate and the
    slot-entry delay: a tiny-deadline task (tau < delta) must be kept
    LOCAL (offloading cannot beat the entry delay)."""
    env = _env(seed=7)
    env.reset()
    # task (i=0,k=0): tiny work -> tau = 0.004/2 = 0.002 s << delta
    env.task_d[0, 0] = 0.02
    env.task_c[0, 0] = 200.0 * 1e-9
    env.task_tau[0, 0] = 0.02 * 1e6 * 200.0 * 1e-9 / env.cfg.std_freq
    env.task_tier[0, 0] = 0
    # task (i=0,k=1): big deadline-tolerant workload -> offloading pays
    env.task_d[0, 1] = 4.0
    env.task_c[0, 1] = 1500.0 * 1e-9
    env.task_tau[0, 1] = 4.0 * 1e6 * 1500.0 * 1e-9 / env.cfg.std_freq
    env.task_tier[0, 1] = 0
    for i in range(1, env.M):
        env.task_d[i, :] = 1.0
        env.task_c[i, :] = 1000.0 * 1e-9
        env.task_tau[i, :] = 1.0 * 1e6 * 1000.0 * 1e-9 / env.cfg.std_freq
    act = greedy_action(env.cfg, env)
    mat = act.reshape(env.cfg.devices, env.cfg.tasks_per_slot + 1)
    assert mat[0, 0] <= 0.25, (
        f"tiny-deadline task offloaded despite tau < delta: rho={mat[0, 0]}")
    assert mat[0, 1] >= 0.5, "deadline-tolerant task not offloaded"


def test_reserve_alpha_below_one_enforced():
    try:
        _env(reserve_alpha=1.0)
    except ValueError:
        return
    raise AssertionError("reserve_alpha=1.0 accepted (low pool starves)")


def test_violation_metric_non_negative():
    """episode_metrics.violation uses positive parts: over-satisfaction
    must not produce a negative 'violation'."""
    env = _env(seed=8)
    env.reset()
    logs = []
    for _ in range(6):
        env.task_d[:] = 0.02
        env.task_c[:] = 200.0 * 1e-9
        env.task_tier[:] = 0
        env.local_q[:] = 0.0
        obs, r, done, info = env.step(np.zeros(env.cfg.devices * (env.cfg.tasks_per_slot + 1)))
        logs.append(info)
    m = env.episode_metrics(logs)
    assert m["violation"] >= 0.0, m["violation"]
    assert all(g.max() <= 0.0 + 1e-12 for g in logs[-1]["gz"])  # over-satisfied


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
