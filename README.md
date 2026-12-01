# Financial PDE Solvers & Stochastic Differential Equations

Numerical analysis and quantitative finance implementations of finite-difference PDE pricing (**Crank-Nicolson + Rannacher smoothing**, **Projected SOR** for American free boundaries, $O(M)$ **C11 Thomas tridiagonal solver**, and a **MATLAB** reference script) alongside **GBM**, **Heston stochastic volatility**, and **Ornstein-Uhlenbeck** SDE simulators with empirical convergence verification.

## Empirical Verification Results

| Experiment | Theoretical Rate / Value | Measured Result |
| :--- | :---: | :---: |
| **Crank-Nicolson + Rannacher Convergence** | $O(N^{-2})$ (order `2.00`) | **Order `2.010`** ($N=640$ abs. error `7.60e-04`) |
| **GBM Euler-Maruyama Strong Convergence** | $O(\Delta t^{0.50})$ | **Slope `0.501`** |
| **GBM Milstein Strong Convergence** | $O(\Delta t^{1.00})$ | **Slope `0.961`** |
| **Heston Implied Volatility Skew** ($\rho = -0.75$) | Downward equity skew | $K=80$: **23.12%** → $K=100$: **18.63%** → $K=120$: **14.58%** |
| **Ornstein-Uhlenbeck Exact MLE** | $(\theta, \mu, \sigma) = (3.50, 1.20, 0.40)$ | **$(3.972, 1.200, 0.402)$** |

![Crank-Nicolson Convergence](figures/cn_convergence.png)
![SDE Strong Convergence](figures/sde_strong_convergence.png)
![Heston Volatility Smile](figures/heston_vol_smile.png)

## Repository Structure

```text
├── csrc/thomas.c                  # O(M) C11 Thomas tridiagonal linear solver
├── matlab/crank_nicolson_bs.m     # MATLAB / GNU Octave reference implementation
├── src/fin_pde/
│   ├── crank_nicolson.py          # European CN + Rannacher, American PSOR, numerical Greeks
│   └── sde.py                     # GBM (Exact/Euler/Milstein), Heston Full Truncation, OU + MLE
├── docs/math_derivations.md       # Von Neumann stability & Itô-Taylor Milstein derivation
├── benchmarks/convergence_study.py
└── tests/
```

## Build & Run

```bash
make                  # Compile C11 Thomas solver (libthomas.dylib / .so)
pytest -v
PYTHONPATH=src python benchmarks/convergence_study.py
```
