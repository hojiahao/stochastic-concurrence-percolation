"""Exact positive invariant-box proof for abort at b=6, c=267/500.

A floating-point cycle location selected the rational box but is not a
proof input.  This script certifies F^2(B) subset int(B) by a rational
mean-value bound, and proves entry from (1,1) by outward rational-grid
interval propagation.  No convergence or global-attractor claim is made.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
import json
import time

OUT = Path(__file__).resolve().parent
C = F(267, 500)
B = 6


@dataclass(frozen=True)
class I:
    lo: F
    hi: F

    def __post_init__(self):
        object.__setattr__(self, "lo", F(self.lo))
        object.__setattr__(self, "hi", F(self.hi))
        assert self.lo <= self.hi

    @staticmethod
    def point(x):
        return I(x, x)

    def __add__(self, other):
        other = as_i(other)
        return I(self.lo+other.lo, self.hi+other.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + -as_i(other)

    def __rsub__(self, other):
        return as_i(other) + -self

    def __mul__(self, other):
        other = as_i(other)
        ends = [self.lo*other.lo, self.lo*other.hi,
                self.hi*other.lo, self.hi*other.hi]
        return I(min(ends), max(ends))

    __rmul__ = __mul__

    def __truediv__(self, x):
        x = F(x)
        assert x != 0
        return self * (1/x)

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        if n == 0:
            return I.point(1)
        ends = [self.lo**n, self.hi**n]
        return I(0 if self.lo <= 0 <= self.hi and n % 2 == 0
                 else min(ends), max(ends))

    def absolute_upper(self):
        return max(abs(self.lo), abs(self.hi))

    def serial(self):
        return [str(self.lo), str(self.hi)]


def as_i(x):
    return x if isinstance(x, I) else I.point(x)


def step(q, m):
    ap, am = 1-q/2+C*m/2, 1-q/2-C*m/2
    return ap**B+am**B-2*(1-q)**B, ap**B-am**B


def jacobian(q, m):
    ap, am = 1-q/2+C*m/2, 1-q/2-C*m/2
    plus, minus = ap**(B-1)+am**(B-1), ap**(B-1)-am**(B-1)
    return [[-B*plus/2+2*B*(1-q)**(B-1), B*C*minus/2],
            [-B*minus/2, B*C*plus/2]]


def matrix_multiply(a, b):
    return [[sum((a[i][k]*b[k][j] for k in range(2)), I.point(0))
             for j in range(2)] for i in range(2)]


def outward_grid(x, den):
    # Integer floor/ceiling, with no floating-point operation.
    lower = (x.lo.numerator*den)//x.lo.denominator
    upper = -((-x.hi.numerator*den)//x.hi.denominator)
    return I(F(lower, den), F(upper, den))


def mean_value_step(q, m):
    """Centered interval form retains cancellations in the exact Jacobian."""
    point = [(x.lo+x.hi)/2 for x in (q, m)]
    radii = [(x.hi-x.lo)/2 for x in (q, m)]
    middle = step(*map(I.point, point))
    J = jacobian(q, m)
    errors = [sum((J[i][j].absolute_upper()*radii[j]
                   for j in range(2)), F(0)) for i in range(2)]
    return tuple(I(value.lo-error, value.hi+error)
                 for value, error in zip(middle, errors))


def run():
    started = time.perf_counter()
    center = [F("0.5071460364747363"), F("0.0465991307257153")]
    radius = [F(1, 10**7), F(1, 10**6)]
    box = [I(x-r, x+r) for x, r in zip(center, radius)]
    image = list(step(*box))
    assert all(0 < x.lo < x.hi < 1 for x in box+image)
    assert box[1].hi < box[0].lo and image[1].hi < image[0].lo
    j0, j1 = jacobian(*box), jacobian(*image)
    j2 = matrix_multiply(j1, j0)
    second_center = step(*step(*map(I.point, center)))
    residual = [(x-as_i(y)).absolute_upper()
                for x, y in zip(second_center, center)]
    derivative_radii = [sum((j2[i][j].absolute_upper()*radius[j]
                             for j in range(2)), F(0))
                        for i in range(2)]
    margins = [radius[i]-residual[i]-derivative_radii[i] for i in range(2)]
    assert min(margins) > 0
    # Short rational bounds intended for the written proof.
    coarse_abs_j2 = [[F(78626, 10**5), F(801, 10**5)],
                     [F(1135, 10**5), F(99409, 10**5)]]
    assert all(j2[i][j].absolute_upper() < coarse_abs_j2[i][j]
               for i in range(2) for j in range(2))
    assert max(residual) < F(1, 10**15)
    coarse_margins = [radius[i]-F(1, 10**15)
                      -sum((coarse_abs_j2[i][j]*radius[j]
                            for j in range(2)), F(0)) for i in range(2)]
    assert coarse_margins[0] > F(1, 10**8)
    assert coarse_margins[1] > F(4, 10**9)
    # A convenient explicit lower bound valid also for the finite prefix.
    mean_floor = F(3, 100)
    assert min(box[1].lo, image[1].lo) > mean_floor

    # Rational interval proof of entry.  The grid bounds bit growth; it is
    # outward rounding, never a truncation of probability or quality.
    den = 10**300
    q = m = I.point(1)
    entry_depth = 4096
    prefix_minimum = F(1)
    checkpoints = []
    for n in range(1, entry_depth+1):
        q, m = [outward_grid(x, den) for x in mean_value_step(q, m)]
        assert 0 < q.lo <= q.hi <= 1
        assert 0 < m.lo <= m.hi <= q.lo
        assert m.lo > mean_floor
        prefix_minimum = min(prefix_minimum, m.lo)
        if n in (1, 256, 1024, 2048, 3072, 4096):
            checkpoints.append({"n": n, "q": q.serial(), "m": m.serial()})
        if n % 512 == 0:
            print(f"entry interval step {n}, elapsed {time.perf_counter()-started:.2f}s", flush=True)
    assert box[0].lo < q.lo <= q.hi < box[0].hi
    assert box[1].lo < m.lo <= m.hi < box[1].hi
    entry_coarse = [I(F(5071460383, 10**10), F(5071460385, 10**10)),
                    I(F(465991795, 10**10), F(465991797, 10**10))]
    assert all(x.lo < y.lo <= y.hi < x.hi
               for x, y in zip(entry_coarse, (q, m)))
    report = {
        "status": "exact rational invariant-box and entry proof passed",
        "protocol": "independent available-input abort; same rank-two edges, common target T, no extra pairs",
        "b": B, "c": str(C), "initial_state": ["1", "1"],
        "center": list(map(str, center)), "radius": list(map(str, radius)),
        "box": [x.serial() for x in box],
        "one_step_image_enclosure": [x.serial() for x in image],
        "two_step_jacobian_enclosure": [[x.serial() for x in row] for row in j2],
        "short_rational_absolute_jacobian_upper": [list(map(str, row)) for row in coarse_abs_j2],
        "short_center_residual_bound": "1/1000000000000000",
        "short_self_mapping_margins_lower": ["1/100000000", "4/1000000000"],
        "two_step_center_residual_upper": list(map(str, residual)),
        "derivative_radius_upper": list(map(str, derivative_radii)),
        "strict_self_mapping_margins": list(map(str, margins)),
        "strict_self_mapping_margins_decimal": list(map(float, margins)),
        "entry_depth": entry_depth, "outward_grid_denominator": str(den),
        "entry_arithmetic": "Centered mean-value interval form using the exact one-step Jacobian, then outward rational-grid rounding",
        "entry_checkpoints": checkpoints,
        "entry_coarse_rational_enclosure": [x.serial() for x in entry_coarse],
        "finite_prefix_mean_lower": str(prefix_minimum),
        "global_mean_lower": str(mean_floor),
        "conclusion": "The perfect-boundary orbit enters B at depth 4096. F^2(B) is strictly inside B, and F(B) also has m>3/100. The entire finite prefix has m>3/100, so inf_n m_n>3/100.",
        "limitations": "No all-initial-state persistence, exact threshold, stable-cycle convergence, or equal-time/operation-cost comparison claimed.",
        "seconds": time.perf_counter()-started,
    }
    (OUT/"abort_persistence_certificate.json").write_text(
        json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "c": str(C),
                      "entry_depth": entry_depth,
                      "global_mean_lower": str(mean_floor),
                      "box_margins": list(map(float, margins)),
                      "seconds": report["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    run()
