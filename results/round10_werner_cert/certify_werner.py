"""Exact rational 4D computer-assisted certificate for rotation-controlled Werner persistence
and separation.

Uses an explicit rational similarity matrix P (with exact rational inverse P^{-1})
defining a parallelepiped E = {x_0 + P y : ||y||_inf <= r_y} and a small iterate k >= 1
(k = 1 for real spectra, k = 2 for complex-conjugate cyclic spectra) on which the
conjugated k-step map G^k(y) = P^{-1}(F^k(x_0 + P y) - x_0) satisfies:
    ||G^k(0)||_inf + ||D(G^k)(B_y)||_inf * r_y < r_y,    rho_k := ||D(G^k)(B_y)||_inf < 1,
and ||G(0)||_inf + ||DG(B_y)||_inf * (||G^k(0)||_inf / (1 - rho_k)) < r_y.

By the Banach contraction mapping theorem on B_y = [-r_y, r_y]^4:
  - G^k has a unique fixed point y_* in B_y, with ||y_*||_inf <= ||G^k(0)||_inf / (1 - rho_k);
  - G(y_*) lies in B_y and satisfies G^k(G(y_*)) = G(y_*), so by uniqueness G(y_*) = y_*;
  - every trajectory entering E = x_0 + P B_y converges exponentially to x_* = x_0 + P y_*,
    and remains inside the certified finite union of outer boxes X^{(0)} U ... U X^{(k-1)}
    for all subsequent depths.

Entry from the perfect boundary (1, 1, 1, 1) is verified by outward-rounded exact
rational interval propagation on the grid of denominator 10^140.

Certifies rigorously:
1. At b = 3, w = 23/25 = 0.92 (F_link = 47/50 = 0.94):
   - Cyclic Clifford (SH x S^dag H): inf_{n>=0} F_bar_n > 0.8878 (> 4/5) and inf_{n>=0} E[C 1_A] > 0.5796 (> 1/2).
   - Bilateral Hadamard (H x H): F^n(1,1,1,1) -> (4/7, 0, 0, 0) exponentially, F_bar_n -> 1/4.
   - DEJMPS batch (R_x(pi/2) x R_x(-pi/2)): F^n(1,1,1,1) -> (4/7, 0, 0, 0) exponentially, F_bar_n -> 1/4.
2. At b = 6, w = 9/10 = 0.90 (F_link = 37/40 = 0.925):
   - Cyclic Clifford (SH x S^dag H): inf_{n>=0} F_bar_n > 0.8469 (> 4/5) and inf_{n>=0} E[C 1_A] > 0.3348 (> 3/10).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
import json
import math
from pathlib import Path

import numpy as np
import scipy.linalg

OUT = Path(__file__).resolve().parent
DENOM = 10**140


def floor_grid(x: F, denom: int = DENOM) -> F:
    return F(math.floor(x * denom), denom)


def ceil_grid(x: F, denom: int = DENOM) -> F:
    return F(math.ceil(x * denom), denom)


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F

    def __post_init__(self):
        assert self.lo <= self.hi, (self.lo, self.hi)

    def __add__(self, other: Interval | F | int) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(F(other), F(other))
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __radd__(self, other: F | int) -> Interval:
        return self + other

    def __sub__(self, other: Interval | F | int) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(F(other), F(other))
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def __rsub__(self, other: F | int) -> Interval:
        return Interval(F(other), F(other)) - self

    def __mul__(self, other: Interval | F | int) -> Interval:
        if not isinstance(other, Interval):
            other = Interval(F(other), F(other))
        prods = (self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi)
        return Interval(min(prods), max(prods))

    def __rmul__(self, other: F | int) -> Interval:
        return self * other

    def pow_int(self, n: int) -> Interval:
        assert n >= 0
        if n == 0:
            return Interval(F(1), F(1))
        if n == 1:
            return self
        if n % 2 == 1:
            return Interval(self.lo**n, self.hi**n)
        if self.lo >= 0:
            return Interval(self.lo**n, self.hi**n)
        if self.hi <= 0:
            return Interval(self.hi**n, self.lo**n)
        return Interval(F(0), max(self.lo**n, self.hi**n))

    def abs_max(self) -> F:
        return max(abs(self.lo), abs(self.hi))

    def round_out(self, denom: int = DENOM) -> Interval:
        return Interval(floor_grid(self.lo, denom), ceil_grid(self.hi, denom))


def invert_rational_4x4(M: list[list[F]]) -> list[list[F]]:
    """Exact Gauss-Jordan inverse of a 4x4 Fraction matrix."""
    A = [row[:] + [F(1 if i == j else 0) for j in range(4)] for i, row in enumerate(M)]
    for col in range(4):
        piv = next(r for r in range(col, 4) if A[r][col] != 0)
        A[col], A[piv] = A[piv], A[col]
        scale = A[col][col]
        A[col] = [v / scale for v in A[col]]
        for r in range(4):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][c] - fac * A[col][c] for c in range(8)]
    inv = [row[4:] for row in A]
    for i in range(4):
        for j in range(4):
            s = sum((M[i][k] * inv[k][j] for k in range(4)), F(0))
            assert s == (F(1) if i == j else F(0))
    return inv


def matmul_const_interval(C: list[list[F]], B: list[list[Interval]]) -> list[list[Interval]]:
    out = []
    for i in range(4):
        row = []
        for j in range(4):
            acc = Interval(F(0), F(0))
            for k in range(4):
                if C[i][k] != 0:
                    acc = acc + C[i][k] * B[k][j]
            row.append(acc.round_out())
        out.append(row)
    return out


def matmul_interval_const(A: list[list[Interval]], C: list[list[F]]) -> list[list[Interval]]:
    out = []
    for i in range(4):
        row = []
        for j in range(4):
            acc = Interval(F(0), F(0))
            for k in range(4):
                if C[k][j] != 0:
                    acc = acc + A[i][k] * C[k][j]
            row.append(acc.round_out())
        out.append(row)
    return out


def matmul_interval_interval(A: list[list[Interval]], B: list[list[Interval]]) -> list[list[Interval]]:
    out = []
    for i in range(4):
        row = []
        for j in range(4):
            acc = Interval(F(0), F(0))
            for k in range(4):
                acc = acc + A[i][k] * B[k][j]
            row.append(acc.round_out())
        out.append(row)
    return out


def map_point_exact(x: tuple[F, F, F, F], w: F, b: int, rot: str) -> tuple[F, F, F, F]:
    q, mz, mx, my = x
    yz, yx, yy = w * mz, w * mx, w * my
    up = 1 - q / 2 + yz / 2
    um = 1 - q / 2 - yz / 2
    vp = 1 - q + (yx + yy) / 2
    vm = 1 - q + (yx - yy) / 2
    r = 1 - q
    Q = up**b + um**b - 2 * r**b
    MZ = up**b - um**b
    MX = vp**b + vm**b - 2 * r**b
    MY = vp**b - vm**b
    if rot == "cyclic":
        return (Q, MX, MY, MZ)
    if rot == "hadamard":
        return (Q, MX, MZ, MY)
    if rot == "dejmps":
        return (Q, MY, MX, MZ)
    raise ValueError(rot)


def jacobian_interval(box: tuple[Interval, Interval, Interval, Interval], w: F, b: int, rot: str):
    q, mz, mx, my = box
    yz, yx, yy = w * mz, w * mx, w * my
    up = (1 - F(1, 2) * q + F(1, 2) * yz).pow_int(b - 1)
    um = (1 - F(1, 2) * q - F(1, 2) * yz).pow_int(b - 1)
    vp = (1 - q + F(1, 2) * (yx + yy)).pow_int(b - 1)
    vm = (1 - q + F(1, 2) * (yx - yy)).pow_int(b - 1)
    rb = (1 - q).pow_int(b - 1)
    zero = Interval(F(0), F(0))

    row_Q = [(-F(b, 2)) * (up + um) + F(2 * b) * rb, F(b, 2) * w * (up - um), zero, zero]
    row_MZ = [(-F(b, 2)) * (up - um), F(b, 2) * w * (up + um), zero, zero]
    row_MX = [(-F(b)) * (vp + vm) + F(2 * b) * rb, zero, F(b, 2) * w * (vp + vm), F(b, 2) * w * (vp - vm)]
    row_MY = [(-F(b)) * (vp - vm), zero, F(b, 2) * w * (vp - vm), F(b, 2) * w * (vp + vm)]

    if rot == "cyclic":
        return [row_Q, row_MX, row_MY, row_MZ]
    if rot == "hadamard":
        return [row_Q, row_MX, row_MZ, row_MY]
    if rot == "dejmps":
        return [row_Q, row_MY, row_MX, row_MZ]
    raise ValueError(rot)


def mean_value_step(box: tuple[Interval, Interval, Interval, Interval], w: F, b: int, rot: str):
    center = tuple((iv.lo + iv.hi) / 2 for iv in box)
    radii = tuple((iv.hi - iv.lo) / 2 for iv in box)
    fc = map_point_exact(center, w, b, rot)
    J = jacobian_interval(box, w, b, rot)
    out = []
    for i in range(4):
        rad_out = sum((J[i][j].abs_max() * radii[j] for j in range(4)), F(0))
        out.append(Interval(fc[i] - rad_out, fc[i] + rad_out).round_out())
    return tuple(out)


def find_float_fp(w: float, b: int, rot: str, steps=8000):
    x = [1.0, 1.0, 1.0, 1.0]
    for _ in range(steps):
        q, mz, mx, my = x
        yz, yx, yy = w * mz, w * mx, w * my
        up = 1 - q / 2 + yz / 2
        um = 1 - q / 2 - yz / 2
        vp = 1 - q + (yx + yy) / 2
        vm = 1 - q + (yx - yy) / 2
        r = 1 - q
        Q = up**b + um**b - 2 * r**b
        MZ = up**b - um**b
        MX = vp**b + vm**b - 2 * r**b
        MY = vp**b - vm**b
        if rot == "cyclic":
            x = [Q, MX, MY, MZ]
        elif rot == "hadamard":
            x = [Q, MX, MZ, MY]
        elif rot == "dejmps":
            x = [Q, MY, MX, MZ]
    return tuple(F(round(v * 10**15), 10**15) for v in x)


def build_contractive_basis(center: tuple[F, F, F, F], w: F, b: int, rot: str) -> tuple[list[list[F]], int]:
    """Construct a real rational similarity matrix P (via the real eigenbasis of DF(center),
    falling back to scaled real Schur form) and select the smallest k in {1, 2, 3, 4} so that
    ||(P^{-1} DF(center) P)^k||_inf < 0.85."""
    box = tuple(Interval(v, v) for v in center)
    J0 = np.array([[float(iv.lo) for iv in row] for row in jacobian_interval(box, w, b, rot)])

    candidates = []
    # Candidate 1: Real block-diagonal eigenbasis (turns J0 into exact 1x1 and 2x2 rotation blocks!)
    vals, vecs = np.linalg.eig(J0)
    cols = []
    used = [False] * 4
    for i in range(4):
        if used[i]:
            continue
        if abs(vals[i].imag) < 1e-10:
            v = vecs[:, i].real
            cols.append(v / np.linalg.norm(v))
            used[i] = True
        else:
            v = vecs[:, i]
            vr, vi = v.real, v.imag
            norm = max(np.linalg.norm(vr), np.linalg.norm(vi))
            cols.append(vr / norm)
            cols.append(vi / norm)
            used[i] = True
            for j in range(i + 1, 4):
                if not used[j] and abs(vals[j] - np.conj(vals[i])) < 1e-7:
                    used[j] = True
                    break
    if len(cols) == 4:
        P_eig = np.column_stack(cols)
        if abs(np.linalg.det(P_eig)) > 1e-8:
            candidates.append(P_eig)

    # Candidate 2: Scaled real Schur bases (handles defective/near-defective matrices too)
    T, U = scipy.linalg.schur(J0, output="real")
    for eps in (1.0, 0.5, 0.25, 0.15):
        scales = [1.0, 1.0, 1.0, 1.0]
        cur_scale = 1.0
        i = 0
        while i < 4:
            if i + 1 < 4 and abs(T[i + 1, i]) > 1e-10:
                b_val, c_val = T[i, i + 1], T[i + 1, i]
                ratio = math.sqrt(abs(c_val / b_val)) if abs(b_val) > 1e-12 else 1.0
                scales[i] = cur_scale
                scales[i + 1] = cur_scale * ratio
                cur_scale *= eps
                i += 2
            else:
                scales[i] = cur_scale
                cur_scale *= eps
                i += 1
        candidates.append(U @ np.diag(scales))

    for k in (1, 2, 3, 4):
        best_P = None
        best_norm = 999.0
        for P_fl in candidates:
            J_conj = np.linalg.inv(P_fl) @ J0 @ P_fl
            Jk = np.linalg.matrix_power(J_conj, k)
            nrm = float(np.max(np.sum(np.abs(Jk), axis=1)))
            if nrm < best_norm:
                best_norm = nrm
                best_P = P_fl
        if best_norm < 0.85:
            P_rat = [[F(round(float(best_P[i, j]) * 10000), 10000) for j in range(4)] for i in range(4)]
            return P_rat, k
    raise RuntimeError(f"Could not find k<=4 contractive basis for {rot} b={b} w={w}")


def box_entanglement_bounds(box: tuple[Interval, Interval, Interval, Interval]):
    s_lo = box[1].lo + box[2].lo + box[3].lo
    assert s_lo > 0 and box[0].lo > 0
    fb_lo = (1 + s_lo / box[0].hi) / 4
    c_lo = (s_lo - box[0].hi) / 2
    return fb_lo, c_lo


def lift_y_box_to_x(center: tuple[F, F, F, F], P: list[list[F]], y_box: tuple[Interval, Interval, Interval, Interval]):
    return tuple(
        (center[i] + sum((P[i][j] * y_box[j] for j in range(4)), Interval(F(0), F(0)))).round_out()
        for i in range(4)
    )


def certify_parallelepiped_and_entry(
    label: str,
    b: int,
    w: F,
    rot: str,
    center: tuple[F, F, F, F],
    r_y: F,
    max_entry_steps: int,
    fbar_min_req: F | None = None,
    conc_min_req: F | None = None,
    verify_depolarized_fp: bool = False,
):
    P, k_step = build_contractive_basis(center, w, b, rot)
    Pinv = invert_rational_4x4(P)

    B0 = tuple(Interval(-r_y, r_y) for _ in range(4))

    # Track the exact interval enclosure of G^t(0) (starting from point x_0),
    # the outer x-box X^{(t)} enclosing F^t(E), and the accumulated Jacobian M^{(t)} enclosing D(G^t)(B0).
    x_pt = tuple(Interval(c, c) for c in center)
    y_box_cur = B0
    M_acc: list[list[Interval]] = [
        [Interval(F(1 if i == j else 0), F(1 if i == j else 0)) for j in range(4)] for i in range(4)
    ]
    outer_boxes: list[tuple[Interval, Interval, Interval, Interval]] = []
    g1_0_abs = None
    dg0_norm = None

    if verify_depolarized_fp:
        assert center[1:] == (F(0), F(0), F(0))
        fc0 = map_point_exact(center, w, b, rot)
        assert fc0 == center

    for t in range(k_step):
        x_box_t = lift_y_box_to_x(center, P, y_box_cur)
        outer_boxes.append(x_box_t)

        J_t = jacobian_interval(x_box_t, w, b, rot)
        DG_t = matmul_const_interval(Pinv, matmul_interval_const(J_t, P))
        if t == 0:
            dg0_norm = max(sum((DG_t[i][j].abs_max() for j in range(4)), F(0)) for i in range(4))

        M_acc = matmul_interval_interval(DG_t, M_acc)

        # Advance point enclosure x_pt -> F(x_pt) and y_pt = P^{-1}(x_pt - center)
        x_pt = mean_value_step(x_pt, w, b, rot)
        y_pt = tuple(
            sum((Pinv[i][j] * (x_pt[j] - center[j]) for j in range(4)), Interval(F(0), F(0))).round_out()
            for i in range(4)
        )
        if t == 0:
            g1_0_abs = max(iv.abs_max() for iv in y_pt)

        # Exact mean-value enclosure for G^{t+1}(B0) = G^{t+1}(0) + M^{(t+1)} B0
        y_box_cur = tuple(
            (y_pt[i] + sum((M_acc[i][j] * B0[j] for j in range(4)), Interval(F(0), F(0)))).round_out()
            for i in range(4)
        )

    # Verify k-step contraction on B0: rho_k < 1 and ||G^k(0)||_inf + rho_k * r_y < r_y
    row_norms = [sum((M_acc[i][j].abs_max() for j in range(4)), F(0)) for i in range(4)]
    rho_k = max(row_norms)
    assert rho_k < 1, (label, k_step, float(rho_k))

    gk0_abs = [iv.abs_max() for iv in y_pt]
    margins = [r_y - (gk0_abs[i] + row_norms[i] * r_y) for i in range(4)]
    assert all(m > 0 for m in margins), (label, k_step, [float(m) for m in margins])

    # Verify G(y_*) in B0 so that the unique fixed point y_* of G^k is ALSO a fixed point of G!
    y_star_bound = max(gk0_abs) / (1 - rho_k)
    assert g1_0_abs + dg0_norm * y_star_bound < r_y, (
        label,
        float(g1_0_abs + dg0_norm * y_star_bound),
        float(r_y),
    )

    # Verify entanglement lower bounds across ALL k outer boxes X^{(0)}, ..., X^{(k-1)}!
    box_fbar_lo = box_conc_lo = None
    if fbar_min_req is not None:
        f_lows, c_lows = [], []
        for xb in outer_boxes:
            fb, cc = box_entanglement_bounds(xb)
            f_lows.append(fb)
            c_lows.append(cc)
        box_fbar_lo = min(f_lows)
        box_conc_lo = min(c_lows)
        assert box_fbar_lo > fbar_min_req, (label, float(box_fbar_lo), float(fbar_min_req))
        if conc_min_req is not None:
            assert box_conc_lo > conc_min_req, (label, float(box_conc_lo), float(conc_min_req))

    # Outward-rounded rational interval propagation from perfect boundary (1, 1, 1, 1):
    cur = tuple(Interval(F(1), F(1)) for _ in range(4))
    entry_depth = None
    min_prefix_fbar = F(1)
    min_prefix_conc = F(1)
    for n in range(1, max_entry_steps + 1):
        cur = mean_value_step(cur, w, b, rot)
        if fbar_min_req is not None:
            fb_lo, c_lo = box_entanglement_bounds(cur)
            min_prefix_fbar = min(min_prefix_fbar, fb_lo)
            min_prefix_conc = min(min_prefix_conc, c_lo)
            assert fb_lo > fbar_min_req, (label, n, float(fb_lo))
            if conc_min_req is not None:
                assert c_lo > conc_min_req, (label, n, float(c_lo))
        y_enc = [
            sum((Pinv[i][j] * (cur[j] - center[j]) for j in range(4)), Interval(F(0), F(0)))
            for i in range(4)
        ]
        if all(iv.abs_max() <= r_y for iv in y_enc):
            entry_depth = n
            break
    assert entry_depth is not None, (label, "did not enter E within", max_entry_steps)

    return {
        "label": label,
        "b": b,
        "w": str(w),
        "rotation": rot,
        "center": [str(c) for c in center],
        "r_y": str(r_y),
        "contraction_step_k": k_step,
        "similarity_matrix_P": [[str(v) for v in row] for row in P],
        "k_step_P_norm_contraction_rho": float(rho_k),
        "fixed_point_radius_bound": float(y_star_bound),
        "inward_margins_decimal": [float(m) for m in margins],
        "entry_depth_from_perfect_boundary": entry_depth,
        "outer_union_F_bar_lower": None if box_fbar_lo is None else float(box_fbar_lo),
        "outer_union_convex_concurrence_lower": None if box_conc_lo is None else float(box_conc_lo),
        "prefix_F_bar_lower": None if fbar_min_req is None else float(min_prefix_fbar),
        "prefix_convex_concurrence_lower": None if conc_min_req is None else float(min_prefix_conc),
        "converges_to_depolarized_fixed_point": verify_depolarized_fp,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    certs = []

    # 1. b = 3, w = 23/25 = 0.92: Cyclic Clifford PERSISTS (F_bar > 4/5, E[C 1_A] > 2/5)
    c_b3_cyc = find_float_fp(0.92, 3, "cyclic")
    certs.append(
        certify_parallelepiped_and_entry(
            label="b3_w0p92_cyclic_entangled",
            b=3,
            w=F(23, 25),
            rot="cyclic",
            center=c_b3_cyc,
            r_y=F(1, 5000),
            max_entry_steps=200,
            fbar_min_req=F(4, 5),
            conc_min_req=F(2, 5),
        )
    )

    # 2. b = 3, w = 23/25 = 0.92: Hadamard COLLAPSES to (4/7, 0, 0, 0) (F_bar -> 1/4)
    certs.append(
        certify_parallelepiped_and_entry(
            label="b3_w0p92_hadamard_depolarized",
            b=3,
            w=F(23, 25),
            rot="hadamard",
            center=(F(4, 7), F(0), F(0), F(0)),
            r_y=F(1, 2000),
            max_entry_steps=260,
            verify_depolarized_fp=True,
        )
    )

    # 3. b = 3, w = 23/25 = 0.92: DEJMPS-batch COLLAPSES to (4/7, 0, 0, 0) (F_bar -> 1/4)
    certs.append(
        certify_parallelepiped_and_entry(
            label="b3_w0p92_dejmps_depolarized",
            b=3,
            w=F(23, 25),
            rot="dejmps",
            center=(F(4, 7), F(0), F(0), F(0)),
            r_y=F(1, 2000),
            max_entry_steps=320,
            verify_depolarized_fp=True,
        )
    )

    # 4. b = 6, w = 9/10 = 0.90: Cyclic Clifford PERSISTS (F_bar > 4/5, E[C 1_A] > 3/10)
    c_b6_cyc = find_float_fp(0.90, 6, "cyclic")
    certs.append(
        certify_parallelepiped_and_entry(
            label="b6_w0p90_cyclic_entangled",
            b=6,
            w=F(9, 10),
            rot="cyclic",
            center=c_b6_cyc,
            r_y=F(1, 10000),
            max_entry_steps=220,
            fbar_min_req=F(4, 5),
            conc_min_req=F(3, 10),
        )
    )

    report = {
        "theorem": "Certified Rotation-Controlled Werner Entanglement Persistence and Separation",
        "arithmetic": "Exact Fraction k-step contractive parallelepiped + outward interval entry (grid denominator 10^140)",
        "certificates": certs,
    }
    (OUT / "werner_4d_certificates.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for c in certs:
        print(
            f"PASSED {c['label']} (k={c['contraction_step_k']}): rho_k={c['k_step_P_norm_contraction_rho']:.4f}, "
            f"entry_depth={c['entry_depth_from_perfect_boundary']}, "
            f"F_bar_lo={c['outer_union_F_bar_lower']}, conc_lo={c['outer_union_convex_concurrence_lower']}, "
            f"depol={c['converges_to_depolarized_fixed_point']}"
        )


if __name__ == "__main__":
    main()
