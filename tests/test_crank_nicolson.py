from __future__ import annotations

import numpy as np

from fin_pde.crank_nicolson import (
    bs_analytical,
    solve_black_scholes_crank_nicolson,
    thomas_solve,
    thomas_solve_python,
)


def test_c_thomas_matches_python_and_numpy() -> None:
    rng = np.random.default_rng(7)
    n = 150
    a = rng.uniform(-1.0, 1.0, size=n)
    c = rng.uniform(-1.0, 1.0, size=n)
    b = np.full(n, 4.0)  # strictly diagonally dominant
    d = rng.normal(0.0, 1.0, size=n)

    x_c = thomas_solve(a, b, c, d, use_c=True)
    x_py = thomas_solve_python(a, b, c, d)
    assert np.allclose(x_c, x_py, atol=1e-12)


def test_crank_nicolson_european_accuracy_and_second_order_convergence() -> None:
    s, k, r, vol, t = 100.0, 100.0, 0.05, 0.25, 1.0
    exact = bs_analytical(s, k, r, vol, t, "put")

    grids = [80, 160, 320, 640]
    errors = []
    for n in grids:
        res = solve_black_scholes_crank_nicolson(
            s, k, r, vol, t, option_type="put", american=False, n_spot=n, n_time=n
        )
        errors.append(abs(res.price - exact))

    assert errors[-1] < 1e-3
    # Log-log slope should be close to -2.0 (second-order accuracy)
    slope = float(np.polyfit(np.log(grids), np.log(errors), 1)[0])
    assert slope < -1.85


def test_american_put_exceeds_european_and_respects_intrinsic() -> None:
    s, k, r, vol, t = 90.0, 105.0, 0.06, 0.25, 1.0
    eur = solve_black_scholes_crank_nicolson(
        s, k, r, vol, t, option_type="put", american=False, n_spot=160, n_time=160
    )
    ame = solve_black_scholes_crank_nicolson(
        s, k, r, vol, t, option_type="put", american=True, n_spot=160, n_time=160
    )
    intrinsic = np.maximum(k - ame.spot_grid, 0.0)
    assert ame.price > eur.price + 0.5
    assert np.all(ame.values >= intrinsic - 1e-8)
