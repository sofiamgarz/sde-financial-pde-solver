#include <stdint.h>
#include <stdlib.h>

/* O(n) Thomas tridiagonal solver: solves A x = d where A has
 * sub-diagonal a[1..n-1], main diagonal b[0..n-1], super-diagonal c[0..n-2].
 */
int32_t thomas_solve(
    int32_t n,
    const double *a,
    const double *b,
    const double *c,
    const double *d,
    double *x_out
) {
    if (n <= 0 || !a || !b || !c || !d || !x_out) return -1;

    double *c_prime = (double *)malloc((size_t)n * sizeof(double));
    double *d_prime = (double *)malloc((size_t)n * sizeof(double));
    if (!c_prime || !d_prime) {
        free(c_prime);
        free(d_prime);
        return -2;
    }

    double denom = b[0];
    if (denom == 0.0) {
        free(c_prime);
        free(d_prime);
        return -3;
    }
    c_prime[0] = (n > 1) ? (c[0] / denom) : 0.0;
    d_prime[0] = d[0] / denom;

    for (int32_t i = 1; i < n; i++) {
        denom = b[i] - a[i] * c_prime[i - 1];
        if (denom == 0.0) {
            free(c_prime);
            free(d_prime);
            return -3;
        }
        c_prime[i] = (i < n - 1) ? (c[i] / denom) : 0.0;
        d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denom;
    }

    x_out[n - 1] = d_prime[n - 1];
    for (int32_t i = n - 2; i >= 0; i--) {
        x_out[i] = d_prime[i] - c_prime[i] * x_out[i + 1];
    }

    free(c_prime);
    free(d_prime);
    return 0;
}
