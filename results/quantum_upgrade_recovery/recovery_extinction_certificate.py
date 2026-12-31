"""Exact recovery extinction certificate at c <= 267/500, b=6.

Discovery trajectories are not used as a proof.  All inequalities are
rational tensor-Bernstein checks, reusing the published project helper.
"""
from pathlib import Path
import importlib.util
import json
import sys

import sympy as s

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.protocol_variants import sequential_moment_step

spec = importlib.util.spec_from_file_location(
    "existing_bernstein", ROOT / "results/round5_b56_bounds/extinction_checks.py")
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)
q, z, t = bc.q, bc.z, bc.t
w = s.symbols("w", real=True)
c0 = s.Rational(267, 500)
lo, hi = s.Rational(333, 500), s.Rational(4, 5)
epsilon = s.Rational(1, 2000)


def recovery_polynomials(branches):
    """Q and R=M/(c*m), polynomial in q and w=(c*m)^2."""
    Q = R = s.Integer(0)
    for _ in range(branches):
        Q, R = (s.expand((1 - 3*q/2)*Q + q + w*R/2),
                s.expand((1 - q/2)*R + 1 - Q/2))
    return Q, R


def run():
    Qw, Rw = recovery_polynomials(6)
    f = s.Rational(2, 3) * (1 - (1 - 3*q/2)**6)
    assert s.expand(Qw.subs(w, 0) - f) == 0
    # Independent check against the already used implementation.
    m = s.symbols("m", real=True)
    Qsrc, Msrc = sequential_moment_step(q, m, c0, 6)
    assert s.expand(Qsrc - Qw.subs(w, c0**2*m**2)) == 0
    assert s.expand(Msrc - c0*m*Rw.subs(w, c0**2*m**2)) == 0
    Q = s.expand(Qw.subs(w, c0**2*q**2*z))
    R = s.expand(Rw.subs(w, c0**2*q**2*z))
    certificates = []
    # Factor w first, so equality at zero quality is handled exactly.
    correction = s.cancel((Qw-f)/w).subs(w, c0**2*q**2*z)
    certificates.append(bc.certify(correction.subs(q, t), (t, z),
                                    "Q >= f: nonnegative quality correction"))
    certificates.append(bc.certify((hi-Q).subs(q, t), (t, z),
                                    "global upper capture Q < 4/5"))
    affine = lo + (hi-lo)*t
    certificates.append(bc.certify(R.subs(q, affine), (t, z),
                                    "R > 0 throughout capture strip"))
    certificates.append(bc.certify((1-epsilon-c0*R).subs(q, affine),
                                    (t, z), "uniform mean contraction"))
    growth = s.cancel(f/q) - 1 - epsilon
    certificates.append(bc.certify(growth.subs(q, lo*t), (t,),
                                    "low-q growth > 1+1/2000"))
    endpoint_values = [s.factor(f.subs(q, x)-lo) for x in (lo, hi)]
    assert min(endpoint_values) > 0
    result = {
        "status": "exact rational certificate passed",
        "protocol": "sequential recovery, skip absent, consume each input at most once; common target station T",
        "branches": 6,
        "edge_parameter_interval": ["0", str(c0)],
        "initial_states": "all 0 <= m <= q <= 1",
        "capture_interval": [str(lo), str(hi)],
        "contraction_factor_after_capture": str(1-epsilon),
        "Q_polynomial_q_w": str(Qw),
        "R_polynomial_q_w": str(Rw),
        "w_definition": "(c*m)^2",
        "parameter_extension": "For c<=c0 use z=(c*m/(c0*q))^2 in [0,1]; Q is unchanged and M/m=c*R<=c0*R since R>0 in strip. c=0 gives zero mean directly.",
        "axis_derivative": str(s.factor(s.diff(f, q))),
        "invariance_endpoint_margins": list(map(str, endpoint_values)),
        "certificates": certificates,
        "conclusion": "Every physical trajectory is captured in 333/500 <= q <= 4/5 after finitely many steps unless q0=0; thereafter m_(n+1) <= (1999/2000)*m_n. Thus m_n -> 0 for every physical initial state.",
        "scope": "Extinction includes c=267/500. This does not identify the exact recovery threshold 243/454, which remains a local linear candidate here.",
    }
    (HERE / "recovery_extinction_certificate.json").write_text(
        json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "c_interval": result["edge_parameter_interval"],
                      "rho": result["contraction_factor_after_capture"],
                      "certificates": [{"label": x["label"],
                                        "minimum": x["minimum"],
                                        "leaf_count": x["leaf_count"]}
                                       for x in certificates]}, indent=2), flush=True)


if __name__ == "__main__":
    run()
