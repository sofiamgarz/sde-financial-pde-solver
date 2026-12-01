% Crank-Nicolson Finite Difference Solver for European Put (Black-Scholes PDE)
% Reference MATLAB / GNU Octave implementation matching Python/C11 solver.
function [price, S, V] = crank_nicolson_bs(S0, K, r, sigma, T, M, N)
    Smax = 4 * K;
    dS = Smax / M;
    dt = T / N;
    S = linspace(0, Smax, M + 1)';
    V = max(K - S, 0);

    idx = (1:M-1)';
    alpha = 0.5 * (sigma^2 * idx.^2 - r * idx);
    beta  = -(sigma^2 * idx.^2 + r);
    gamma = 0.5 * (sigma^2 * idx.^2 + r * idx);

    A = diag(1 - 0.5 * dt * beta) ...
        + diag(-0.5 * dt * alpha(2:end), -1) ...
        + diag(-0.5 * dt * gamma(1:end-1), 1);

    for step = 1:N
        tau = step * dt;
        v0_next = K * exp(-r * tau);
        rhs = 0.5 * dt * alpha .* V(1:M-1) ...
            + (1 + 0.5 * dt * beta) .* V(2:M) ...
            + 0.5 * dt * gamma .* V(3:M+1);
        rhs(1) = rhs(1) + 0.5 * dt * alpha(1) * v0_next;

        V_inner = A \ rhs;
        V = [v0_next; V_inner; 0];
    end

    price = interp1(S, V, S0, 'linear');
end
