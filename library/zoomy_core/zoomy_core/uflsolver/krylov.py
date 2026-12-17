"""BiCGStab for the pressure solve of `ChorinUFLSolver`, with global inner products.

The pressure operator `A(P) = R(P) - R(0)` is sparse, non-symmetric, with complex eigenvalues and an
indefinite symmetric part (measured, ANALYSIS 68: CG fails, BiCGStab converges).  BiCGStab needs
two matvecs and four inner products per iteration and no stored basis, where GMRES(m) needs an
orthogonalisation against m vectors (m global reductions per iteration in parallel).  The vectors
are the rank's owned unknowns; `dot` is the global inner product (`UFLHost.dot`), so the same
code runs on one rank and on many.

References:
    van der Vorst 1992, https://doi.org/10.1137/0913035
"""
import numpy as np


def bicgstab(matvec, b, dot, tol, maxiter, x0=None, restarts=5):
    """Solve `matvec(x) = b` from `x0` (zero) to `sqrt(dot(r, r)) <= tol sqrt(dot(b, b))`.

    BiCGStab updates its residual by a recurrence, which on a non-normal operator drifts from
    `b - A x`; when the recurrence reports convergence the true residual is formed (one matvec) and
    the iteration restarts from `x` if it is not met (at most `restarts` times).

    Returns `(x, iterations, true relative residual)`; stops on a breakdown (`rho` or `omega` zero)
    with the residual reached.
    """
    b = np.asarray(b, dtype=float)
    nb = float(np.sqrt(dot(b, b)))
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    if nb == 0.0:
        return np.zeros_like(b), 0, 0.0
    k = 0
    for _ in range(restarts + 1):
        r = b - matvec(x)
        res = float(np.sqrt(dot(r, r))) / nb
        if res <= tol:
            break
        r_hat = r.copy()
        rho = alpha = omega = 1.0
        v = p = np.zeros_like(b)
        rec = res
        while rec > tol and k < maxiter:
            rho_new = dot(r_hat, r)
            if rho_new == 0.0 or omega == 0.0:
                break
            beta = (rho_new / rho) * (alpha / omega)
            p = r + beta * (p - omega * v)
            v = matvec(p)
            alpha = rho_new / dot(r_hat, v)
            s = r - alpha * v
            t = matvec(s)
            omega = dot(t, s) / dot(t, t)
            x = x + alpha * p + omega * s
            r = s - omega * t
            rho = rho_new
            rec = float(np.sqrt(dot(r, r))) / nb
            k += 1
        if k >= maxiter:
            r = b - matvec(x)
            res = float(np.sqrt(dot(r, r))) / nb
            break
    else:
        r = b - matvec(x)
        res = float(np.sqrt(dot(r, r))) / nb
    return x, k, res
