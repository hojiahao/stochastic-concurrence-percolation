"""The deterministic self-averaging approximation in Wang et al. (2026).

These are NOT exact recursions for a stochastic quantum network.  The cavity
map implements Supplementary Eqs. S45--S46.  The two root conventions found
in S46 and S47--S48 are deliberately exposed separately.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

TABLE3 = {3: .8109, 4: .7502, 5: .7273, 6: .7206, 7: .7213,
          8: .7257, 9: .7318, 10: .7387, 11: .7458}


def purification_probability(y, branches: int):
    """Probability of retaining the accepted branch for identical inputs."""
    if branches < 1 or int(branches) != branches:
        raise ValueError("branches must be a positive integer")
    y = np.asarray(y, dtype=float)
    if np.any((y < 0) | (y > 1)):
        raise ValueError("concurrence must be in [0, 1]")
    return ((1 + y) / 2) ** branches + ((1 - y) / 2) ** branches


def parallel_real(y, branches):
    """Analytic continuation g(y,n)=tanh(n atanh(y)), n>=0.

    Noninteger n is the paper's self-averaging approximation, not a physical
    fractional number of inputs.
    """
    y, branches = np.broadcast_arrays(np.asarray(y, float), np.asarray(branches, float))
    if np.any((y < 0) | (y > 1)) or np.any(branches < 0):
        raise ValueError("require y in [0,1] and branches >= 0")
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.tanh(branches * np.arctanh(y))
    return np.where(branches == 0, 0., value)


def cavity_step(x, c, degree: int):
    if degree < 3:
        raise ValueError("the threshold audit uses degree >= 3")
    y = np.asarray(x) * np.asarray(c)
    m = degree - 1
    return parallel_real(y, m * purification_probability(y, m))


def root_s46(cavity, c, degree: int):
    """Finite-tree root has k descendants in Eq. S46."""
    y = np.asarray(cavity) * np.asarray(c)
    return parallel_real(y, degree * purification_probability(y, degree))


def root_s47(cavity, c, degree: int):
    """Eq. S47 root is Para(C'_SC, y), y=c*C'_SC.

    At a cavity fixed point this equals g(y,1+(k-1)p_{k-1}(y)).
    It is not generally equal to the root expression in S46.
    """
    y = np.asarray(cavity) * np.asarray(c)
    return (np.asarray(cavity) + y) / (1 + np.asarray(cavity) * y)


def finite_depth(c, degree: int, depth: int):
    """S46 from perfect boundary messages; depth counts root-boundary links."""
    if depth < 1:
        raise ValueError("depth must be >= 1")
    x = np.ones_like(np.asarray(c, float))
    for _ in range(depth - 1):
        x = cavity_step(x, c, degree)
    return root_s46(x, c, degree)


def critical_curve(y, degree: int):
    """c(y)=y/g(y,(k-1)p_{k-1}(y)); extended continuously at endpoints."""
    m = degree - 1
    y = np.asarray(y, float)
    denominator = parallel_real(y, m * purification_probability(y, m))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = y / denominator
    return np.where(y == 0, 2. ** (m - 1) / m, result)


def threshold(degree: int):
    """Bracket the global candidate with a grid and refine with scipy.

    This is a reproducible numerical minimum, not a certified interval proof.
    The grid and endpoints are retained in the audit to detect a missed basin.
    """
    grid = np.linspace(0., 1., 20001)
    values = critical_curve(grid, degree)
    best = int(np.argmin(values))
    lo, hi = grid[max(0, best - 2)], grid[min(len(grid) - 1, best + 2)]
    solved = minimize_scalar(lambda y: float(critical_curve(y, degree)),
                             bounds=(lo, hi), method="bounded",
                             options={"xatol": 1e-14})
    if not solved.success:
        raise RuntimeError(solved.message)
    y = float(solved.x)
    c = float(solved.fun)
    x = y / c
    delta = 1e-5
    derivative = float((cavity_step(x + delta, c, degree)
                        - cavity_step(x - delta, c, degree)) / (2 * delta))
    root46 = float(root_s46(x, c, degree))
    root47 = float(root_s47(x, c, degree))
    return {"degree": degree, "threshold": c, "table3": TABLE3[degree],
            "table3_difference": c - TABLE3[degree], "y_at_minimum": y,
            "critical_cavity": x, "cavity_derivative": derivative,
            "root_s46_at_saddle": root46, "root_s47_at_saddle": root47,
            "root_convention_difference": root46 - root47,
            "grid_minimum": float(values[best]),
            "two_thirds_approximation": float(critical_curve(2 / 3, degree)),
            "fixed_point_residual": float(cavity_step(x, c, degree) - x)}
