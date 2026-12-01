# Mathematical Derivations & Stability Analysis

## 1. Crank-Nicolson Von Neumann Stability
Consider the log-transformed Black-Scholes heat equation $\partial_\tau u = \nu \partial_{xx} u$ ($\nu = \sigma^2 / 2 > 0$). Applying the $\theta$-scheme with $\theta = \frac{1}{2}$ (Crank-Nicolson) to a Fourier mode $u_j^n = G^n e^{i k j \Delta x}$ gives the amplification factor:

$$G(k) = \frac{1 - 2 \lambda \sin^2\!\left(\frac{k \Delta x}{2}\right)}{1 + 2 \lambda \sin^2\!\left(\frac{k \Delta x}{2}\right)}, \qquad \lambda = \frac{\nu \Delta \tau}{\Delta x^2} > 0.$$

Since $2 \lambda \sin^2(\cdot) \ge 0$, we have $|G(k)| \le 1$ for **all** $\lambda > 0$: Crank-Nicolson is **unconditionally stable** and second-order accurate $O(\Delta \tau^2 + \Delta x^2)$.

However, as $\lambda \to \infty$, $G(\pi/\Delta x) \to -1$, meaning non-smooth initial data (such as the option payoff kink at $S = K$) can produce weakly damped oscillations. **Rannacher smoothing** replaces the first 2 steps with fully implicit ($\theta = 1$) half-steps, where $G(\pi/\Delta x) = (1 + 4\lambda)^{-1} \to 0$, cleanly damping high-frequency error while preserving global second-order accuracy.

## 2. Thomas Tridiagonal Complexity
Forward elimination sweeps $i = 1, \dots, n-1$ in $O(1)$ operations per row, followed by back-substitution $i = n-2, \dots, 0$, yielding $O(n)$ time and $O(n)$ memory versus $O(n^3)$ for dense Gaussian elimination.

## 3. Milstein Strong Convergence via Itô-Taylor Expansion
For $dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$, the Euler-Maruyama scheme truncates the stochastic Itô-Taylor expansion at $O(\sqrt{\Delta t})$ strong error. Retaining the iterated stochastic integral $\int_t^{t+\Delta t} \int_t^s dW_u\,dW_s = \frac{1}{2}((\Delta W)^2 - \Delta t)$ yields the Milstein scheme:

$$S_{n+1} = S_n + \mu S_n \Delta t + \sigma S_n \Delta W_n + \frac{1}{2}\sigma^2 S_n \left((\Delta W_n)^2 - \Delta t\right),$$

improving strong convergence from $O(\Delta t^{1/2})$ to $O(\Delta t)$.
