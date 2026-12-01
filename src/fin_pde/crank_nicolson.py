from __future__ import annotations

import ctypes
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


def _load_c_thomas() -> ctypes.CDLL | None:
    root = Path(__file__).resolve().parents[2]
    ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = root / f"libthomas.{ext}"
    if not lib_path.exists():
        return None
    lib = ctypes.CDLL(str(lib_path))
    ptr = ctypes.POINTER(ctypes.c_double)
    lib.thomas_solve.argtypes = [ctypes.c_int32, ptr, ptr, ptr, ptr, ptr]
    lib.thomas_solve.restype = ctypes.c_int32
    return lib


_C_LIB = _load_c_thomas()


def thomas_solve_python(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """Pure NumPy O(n) Thomas algorithm for tridiagonal linear systems."""
    n = len(b)
    cp = np.empty(n, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)
    cp[0] = c[0] / b[0] if n > 1 else 0.0
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / denom if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = np.empty(n, dtype=np.float64)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def thomas_solve(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, *, use_c: bool = True
) -> np.ndarray:
    """Solve tridiagonal system Ax = d via C11 accelerator if available."""
    if use_c and _C_LIB is not None:
        a_c = np.ascontiguousarray(a, dtype=np.float64)
        b_c = np.ascontiguousarray(b, dtype=np.float64)
        c_c = np.ascontiguousarray(c, dtype=np.float64)
        d_c = np.ascontiguousarray(d, dtype=np.float64)
        out = np.empty_like(b_c)
        ptr = ctypes.POINTER(ctypes.c_double)
        rc = _C_LIB.thomas_solve(
            len(b_c),
            a_c.ctypes.data_as(ptr),
            b_c.ctypes.data_as(ptr),
            c_c.ctypes.data_as(ptr),
            d_c.ctypes.data_as(ptr),
            out.ctypes.data_as(ptr),
        )
        if rc == 0:
            return out
    return thomas_solve_python(a, b, c, d)


def bs_analytical(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    maturity: float,
    option_type: Literal["call", "put"] = "call",
) -> float:
    """Exact Black-Scholes formula for European Call/Put (zero dividends)."""
    if maturity <= 0.0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
    sig_t = vol * math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * maturity) / sig_t
    d2 = d1 - sig_t
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))  # noqa: E731
    if option_type == "call":
        return spot * cdf(d1) - strike * math.exp(-rate * maturity) * cdf(d2)
    return strike * math.exp(-rate * maturity) * cdf(-d2) - spot * cdf(-d1)


@dataclass(frozen=True)
class PdeResult:
    price: float
    delta: float
    gamma: float
    theta: float
    spot_grid: np.ndarray
    values: np.ndarray


def _psor_tridiagonal(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    rhs: np.ndarray,
    payoff: np.ndarray,
    x_init: np.ndarray,
    omega: float = 1.25,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> np.ndarray:
    """Projected Successive Over-Relaxation for American free-boundary linear complementarity."""
    x = x_init.copy()
    n = len(b)
    for _ in range(max_iter):
        max_diff = 0.0
        for i in range(n):
            left = a[i] * x[i - 1] if i > 0 else 0.0
            right = c[i] * x[i + 1] if i < n - 1 else 0.0
            gs = (rhs[i] - left - right) / b[i]
            new_val = max(payoff[i], x[i] + omega * (gs - x[i]))
            diff = abs(new_val - x[i])
            if diff > max_diff:
                max_diff = diff
            x[i] = new_val
        if max_diff < tol:
            break
    return x


def solve_black_scholes_crank_nicolson(
    spot: float,
    strike: float,
    rate: float,
    vol: float,
    maturity: float,
    option_type: Literal["call", "put"] = "put",
    american: bool = False,
    n_spot: int = 200,
    n_time: int = 200,
    s_max_mult: float = 4.0,
    rannacher_steps: int = 2,
    use_c: bool = True,
) -> PdeResult:
    """Solve Black-Scholes PDE backward via Crank-Nicolson + Rannacher smoothing.

    PDE: dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V = 0.
    Uses Rannacher implicit half-steps near expiry to damp payoff-kink oscillations at S = K.
    """
    s_max = strike * s_max_mult
    ds = s_max / n_spot
    dt = maturity / n_time

    grid = np.linspace(0.0, s_max, n_spot + 1)
    idx = np.arange(1, n_spot, dtype=np.float64)

    # Spatial operator coefficients: L[V]_i = alpha_i V_{i-1} + beta_i V_i + gamma_i V_{i+1}
    alpha = 0.5 * (vol**2 * idx**2 - rate * idx)
    beta = -(vol**2 * idx**2 + rate)
    gamma = 0.5 * (vol**2 * idx**2 + rate * idx)

    if option_type == "call":
        payoff_full = np.maximum(grid - strike, 0.0)
    else:
        payoff_full = np.maximum(strike - grid, 0.0)

    v = payoff_full.copy()
    payoff_inner = payoff_full[1:-1]

    def boundary_values(tau: float) -> tuple[float, float]:
        if option_type == "call":
            return 0.0, s_max - strike * math.exp(-rate * tau)
        if american:
            return strike, 0.0
        return strike * math.exp(-rate * tau), 0.0

    def step_theta_scheme(
        v_curr: np.ndarray, tau_prev: float, tau_next: float, step_dt: float, theta: float
    ) -> np.ndarray:
        """Advance backward by step_dt with theta=1.0 (fully implicit) or theta=0.5 (CN)."""
        a_lhs = -theta * step_dt * alpha
        b_lhs = 1.0 - theta * step_dt * beta
        c_lhs = -theta * step_dt * gamma

        v0_prev, vn_prev = boundary_values(tau_prev)
        v0_next, vn_next = boundary_values(tau_next)

        rhs = (
            (1.0 - theta) * step_dt * alpha * v_curr[:-2]
            + (1.0 + (1.0 - theta) * step_dt * beta) * v_curr[1:-1]
            + (1.0 - theta) * step_dt * gamma * v_curr[2:]
        )
        rhs[0] += theta * step_dt * alpha[0] * v0_next
        rhs[-1] += theta * step_dt * gamma[-1] * vn_next
        # Note v_curr[0] and v_curr[-1] already hold v0_prev / vn_prev
        _ = v0_prev, vn_prev

        if american:
            v_inner = _psor_tridiagonal(a_lhs, b_lhs, c_lhs, rhs, payoff_inner, v_curr[1:-1])
        else:
            v_inner = thomas_solve(a_lhs, b_lhs, c_lhs, rhs, use_c=use_c)

        v_next = np.empty_like(v_curr)
        v_next[0] = v0_next
        v_next[-1] = vn_next
        v_next[1:-1] = v_inner
        return v_next

    v_prev_step = v.copy()
    for step in range(1, n_time + 1):
        tau_prev = (step - 1) * dt
        tau_next = step * dt
        v_prev_step = v.copy()
        if step <= rannacher_steps:
            # Two implicit half-steps damp high-frequency error at the strike kink
            tau_mid = tau_prev + 0.5 * dt
            v = step_theta_scheme(v, tau_prev, tau_mid, 0.5 * dt, theta=1.0)
            v = step_theta_scheme(v, tau_mid, tau_next, 0.5 * dt, theta=1.0)
        else:
            v = step_theta_scheme(v, tau_prev, tau_next, dt, theta=0.5)

    # Interpolate price and numerical Greeks at requested spot
    price = float(np.interp(spot, grid, v))
    k = int(np.clip(round(spot / ds), 1, n_spot - 1))
    delta = float((v[k + 1] - v[k - 1]) / (2.0 * ds))
    gamma_val = float((v[k + 1] - 2.0 * v[k] + v[k - 1]) / (ds**2))
    theta_val = float((v_prev_step[k] - v[k]) / dt)

    return PdeResult(
        price=price,
        delta=delta,
        gamma=gamma_val,
        theta=theta_val,
        spot_grid=grid,
        values=v,
    )
