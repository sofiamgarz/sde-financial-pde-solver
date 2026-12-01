from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from fin_pde.crank_nicolson import bs_analytical, solve_black_scholes_crank_nicolson
from fin_pde.sde import (
    HestonParams,
    estimate_ou_mle,
    simulate_gbm_comparison,
    simulate_heston,
    simulate_ornstein_uhlenbeck,
)


def _implied_vol_call(price: float, s: float, k: float, r: float, t: float) -> float:
    return float(brentq(lambda v: bs_analytical(s, k, r, v, t, "call") - price, 1e-4, 3.0))


def main() -> None:
    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    fig_dir.mkdir(exist_ok=True)

    # 1. Crank-Nicolson Convergence Study
    s, k, r, vol, t = 100.0, 100.0, 0.05, 0.25, 1.0
    exact = bs_analytical(s, k, r, vol, t, "put")
    grids = [40, 80, 160, 320, 640]
    cn_errs = [
        abs(
            solve_black_scholes_crank_nicolson(
                s, k, r, vol, t, option_type="put", american=False, n_spot=n, n_time=n
            ).price
            - exact
        )
        for n in grids
    ]
    cn_order = -float(np.polyfit(np.log(grids), np.log(cn_errs), 1)[0])
    print(
        f"Crank-Nicolson empirical convergence order: {cn_order:.3f} "
        f"(N=640 err={cn_errs[-1]:.2e})"
    )

    plt.figure(figsize=(6.5, 4.2))
    plt.loglog(grids, cn_errs, "o-", label=f"Crank-Nicolson + Rannacher (order={cn_order:.2f})")
    ref = cn_errs[0] * (np.array(grids, dtype=float) / grids[0]) ** (-2.0)
    plt.loglog(grids, ref, "--", label="Theoretical $O(N^{-2})$")
    plt.xlabel("Grid Resolution $N = N_S = N_t$")
    plt.ylabel("Absolute Pricing Error at $S=K$")
    plt.title("Black-Scholes Crank-Nicolson Convergence")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "cn_convergence.png", dpi=150)
    plt.close()

    # 2. SDE Strong Convergence: Euler-Maruyama vs Milstein
    steps = [16, 32, 64, 128, 256]
    e_err, m_err = [], []
    for n in steps:
        s_ex, s_eu, s_mi = simulate_gbm_comparison(100.0, 0.05, 0.40, 1.0, n, 20_000, seed=42)
        e_err.append(float(np.mean(np.abs(s_eu - s_ex))))
        m_err.append(float(np.mean(np.abs(s_mi - s_ex))))
    dts = 1.0 / np.array(steps)
    eu_order = float(np.polyfit(np.log(dts), np.log(e_err), 1)[0])
    mi_order = float(np.polyfit(np.log(dts), np.log(m_err), 1)[0])
    print(f"GBM strong order: Euler-Maruyama={eu_order:.3f}, Milstein={mi_order:.3f}")

    plt.figure(figsize=(6.5, 4.2))
    plt.loglog(dts, e_err, "o-", label=f"Euler-Maruyama (slope={eu_order:.2f})")
    plt.loglog(dts, m_err, "s-", label=f"Milstein (slope={mi_order:.2f})")
    plt.xlabel("Time Step $\\Delta t$")
    plt.ylabel("Strong Error $\\mathbb{E}[|\\hat{S}_T - S_T|]$")
    plt.title("GBM Strong Convergence: Euler-Maruyama vs. Milstein")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "sde_strong_convergence.png", dpi=150)
    plt.close()

    # 3. Heston Implied Volatility Skew
    params = HestonParams(s0=100.0, v0=0.04, rate=0.04, kappa=2.0, theta=0.04, xi=0.50, rho=-0.75)
    s_t, _ = simulate_heston(params, maturity=1.0, n_steps=252, n_paths=60_000, seed=7)
    strikes = np.linspace(80.0, 120.0, 9)
    ivs = []
    for strike in strikes:
        call_px = float(np.mean(np.maximum(s_t - strike, 0.0)) * np.exp(-params.rate * 1.0))
        ivs.append(_implied_vol_call(call_px, params.s0, float(strike), params.rate, 1.0) * 100.0)
    print(
        f"Heston IV skew (rho={params.rho}): K=80 -> {ivs[0]:.2f}%, "
        f"K=100 -> {ivs[4]:.2f}%, K=120 -> {ivs[-1]:.2f}%"
    )

    plt.figure(figsize=(6.5, 4.2))
    plt.plot(strikes, ivs, "o-", color="navy")
    plt.xlabel("Strike $K$")
    plt.ylabel("Implied Volatility (%)")
    plt.title("Heston Stochastic Volatility Smile ($\\rho = -0.75, \\xi = 0.50$)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "heston_vol_smile.png", dpi=150)
    plt.close()

    # 4. Ornstein-Uhlenbeck MLE
    path = simulate_ornstein_uhlenbeck(0.5, 3.5, 1.2, 0.4, 1 / 252, 20_000, seed=9)
    th, mu, sig = estimate_ou_mle(path, 1 / 252)
    print(f"OU MLE recovery (true 3.50, 1.20, 0.40): est=({th:.3f}, {mu:.3f}, {sig:.3f})")


if __name__ == "__main__":
    main()
