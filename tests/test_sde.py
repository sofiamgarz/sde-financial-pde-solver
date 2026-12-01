from __future__ import annotations

import numpy as np

from fin_pde.sde import (
    HestonParams,
    estimate_ou_mle,
    simulate_gbm_comparison,
    simulate_heston,
    simulate_ornstein_uhlenbeck,
)


def test_gbm_milstein_beats_euler_strong_order() -> None:
    steps_list = [16, 32, 64, 128]
    euler_err, milstein_err = [], []
    for n in steps_list:
        s_ex, s_eu, s_mi = simulate_gbm_comparison(
            s0=100.0, mu=0.05, sigma=0.40, maturity=1.0, n_steps=n, n_paths=15_000, seed=42
        )
        euler_err.append(float(np.mean(np.abs(s_eu - s_ex))))
        milstein_err.append(float(np.mean(np.abs(s_mi - s_ex))))

    dts = 1.0 / np.array(steps_list)
    slope_euler = float(np.polyfit(np.log(dts), np.log(euler_err), 1)[0])
    slope_milstein = float(np.polyfit(np.log(dts), np.log(milstein_err), 1)[0])

    assert 0.38 < slope_euler < 0.65
    assert 0.85 < slope_milstein < 1.15
    assert milstein_err[-1] < euler_err[-1]


def test_ornstein_uhlenbeck_mle_recovery() -> None:
    theta_true, mu_true, sigma_true = 3.5, 1.2, 0.4
    dt = 1.0 / 252.0
    path = simulate_ornstein_uhlenbeck(
        x0=0.5, theta=theta_true, mu=mu_true, sigma=sigma_true, dt=dt, n_steps=20_000, seed=9
    )
    th, mu, sig = estimate_ou_mle(path, dt)
    assert abs(th - theta_true) / theta_true < 0.15
    assert abs(mu - mu_true) < 0.08
    assert abs(sig - sigma_true) / sigma_true < 0.05


def test_heston_non_negative_variance_and_martingale_expectation() -> None:
    params = HestonParams(s0=100.0, v0=0.04, rate=0.04, kappa=2.0, theta=0.04, xi=0.45, rho=-0.7)
    s_t, v_t = simulate_heston(params, maturity=1.0, n_steps=252, n_paths=40_000, seed=12)
    assert np.all(v_t >= 0.0)
    assert np.all(s_t > 0.0)
    # Risk-neutral E[e^{-rT} S_T] ~= S_0
    disc_mean = float(np.mean(s_t) * np.exp(-params.rate * 1.0))
    assert abs(disc_mean - params.s0) < 0.6
