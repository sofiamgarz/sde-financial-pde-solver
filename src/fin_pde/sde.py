from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def simulate_gbm_comparison(
    s0: float,
    mu: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate exact, Euler-Maruyama, and Milstein terminal GBM values on identical Brownian paths.

    Returns (s_exact, s_euler, s_milstein) each of shape (n_paths,).
    """
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    dw = rng.normal(0.0, sqrt_dt, size=(n_paths, n_steps))

    w_t = np.sum(dw, axis=1)
    s_exact = s0 * np.exp((mu - 0.5 * sigma**2) * maturity + sigma * w_t)

    s_euler = np.full(n_paths, s0, dtype=np.float64)
    s_milstein = np.full(n_paths, s0, dtype=np.float64)
    for k in range(n_steps):
        d = dw[:, k]
        s_euler += mu * s_euler * dt + sigma * s_euler * d
        s_milstein += (
            mu * s_milstein * dt
            + sigma * s_milstein * d
            + 0.5 * (sigma**2) * s_milstein * (d**2 - dt)
        )

    return s_exact, s_euler, s_milstein


@dataclass(frozen=True)
class HestonParams:
    s0: float = 100.0
    v0: float = 0.04       # initial variance (20% vol)
    rate: float = 0.04
    kappa: float = 2.0     # mean reversion speed
    theta: float = 0.04    # long-run variance
    xi: float = 0.45       # vol of vol
    rho: float = -0.70     # spot-vol correlation (negative -> equity skew)


def simulate_heston(
    params: HestonParams,
    maturity: float,
    n_steps: int = 252,
    n_paths: int = 20_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Heston stochastic volatility via Full Truncation Euler (Lord et al., 2010).

    Returns terminal (S_T, v_T) arrays of shape (n_paths,).
    """
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    rho_perp = math.sqrt(max(0.0, 1.0 - params.rho**2))

    log_s = np.full(n_paths, math.log(params.s0), dtype=np.float64)
    v = np.full(n_paths, params.v0, dtype=np.float64)

    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = params.rho * z1 + rho_perp * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)

        log_s += (params.rate - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * z1
        v += params.kappa * (params.theta - v_pos) * dt + params.xi * sqrt_v * sqrt_dt * z2

    return np.exp(log_s), np.maximum(v, 0.0)


def simulate_ornstein_uhlenbeck(
    x0: float,
    theta: float,
    mu: float,
    sigma: float,
    dt: float,
    n_steps: int,
    seed: int = 42,
) -> np.ndarray:
    """Exact Gaussian transition simulation of dX_t = theta * (mu - X_t) dt + sigma dW_t."""
    rng = np.random.default_rng(seed)
    x = np.empty(n_steps + 1, dtype=np.float64)
    x[0] = x0
    e_neg = math.exp(-theta * dt)
    std = sigma * math.sqrt((1.0 - math.exp(-2.0 * theta * dt)) / (2.0 * theta))
    z = rng.standard_normal(n_steps)
    for t in range(n_steps):
        x[t + 1] = x[t] * e_neg + mu * (1.0 - e_neg) + std * z[t]
    return x


def estimate_ou_mle(path: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Closed-form Maximum Likelihood Estimator for Ornstein-Uhlenbeck (theta, mu, sigma)."""
    x_prev = path[:-1]
    x_next = path[1:]
    n = len(x_prev)

    sx = float(np.sum(x_prev))
    sy = float(np.sum(x_next))
    sxx = float(np.sum(x_prev * x_prev))
    sxy = float(np.sum(x_prev * x_next))
    syy = float(np.sum(x_next * x_next))

    denom = n * sxx - sx * sx
    a = (n * sxy - sx * sy) / denom
    a = float(np.clip(a, 1e-6, 1.0 - 1e-9))
    b = (sy - a * sx) / n

    mu_hat = b / (1.0 - a)
    theta_hat = -math.log(a) / dt
    resid_var = (
        syy - 2.0 * a * sxy - 2.0 * b * sy + a * a * sxx + 2.0 * a * b * sx + n * b * b
    ) / n
    sigma_hat = math.sqrt(max(resid_var, 1e-16) * 2.0 * theta_hat / (1.0 - a * a))
    return theta_hat, mu_hat, sigma_hat
