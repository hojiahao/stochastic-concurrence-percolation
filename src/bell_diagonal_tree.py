"""Mean-substate recursions for explicitly specified Bell-diagonal protocols.

Bell order is (Phi+, Psi+, Phi-, Psi-), or index x + 2*z.  Correlator
order is (q, m_Z, m_X, m_Y), where m_Z=Tr(sigma ZZ),
m_X=Tr(sigma XX), m_Y=-Tr(sigma YY), and q=Tr(sigma).  Here sigma is
the UNNORMALIZED mean density operator on the present-output sector.
Its nonlinear entanglement is not the ensemble mean of entanglement.

The power formula applies to ordinary bilateral-CNOT Z-parity checks on
all available inputs, with abort on the first rejected check.  Missing
inputs are skipped; an available singleton passes through unchanged.
Standard binary DEJMPS is provided separately with its input rotations.
No retry, quality-dependent selection, or shared-resource dependence is
included.  Functions retain exact scalar arithmetic when given Fraction.
"""

from functools import reduce
from operator import mul


BELL_ORDER = ("Phi+", "Psi+", "Phi-", "Psi-")
CORRELATOR_ORDER = ("q", "mZ=<ZZ>", "mX=<XX>", "mY=-<YY>")
CHARACTERS = ((1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))


def _product(values):
    return reduce(mul, values, 1)


def probabilities_to_correlators(probabilities):
    """Transform subnormalized Bell weights into (q, mZ, mX, mY)."""
    p = tuple(probabilities)
    if len(p) != 4:
        raise ValueError("Expected four Bell weights in the documented order")
    return (sum(p),) + tuple(sum(s * v for s, v in zip(axis, p))
                             for axis in CHARACTERS)


def correlators_to_probabilities(q, mz, mx, my):
    """Inverse transform; physical inputs have nonnegative Bell weights."""
    return ((q + mz + mx + my) / 4, (q - mz + mx - my) / 4,
            (q + mz - mx - my) / 4, (q - mz - mx + my) / 4)


def swap_probabilities(a, b):
    """Pauli-corrected Bell swapping: independent label XOR convolution."""
    return tuple(sum(a[j] * b[i ^ j] for j in range(4)) for i in range(4))


def bilateral_cnot_accept(a, b):
    """Unnormalized retained state; accept target computational records 00/11.

    The first pair controls the second pair on both sides.  In Bell labels,
    accept x_a=x_b and retain (x_a, z_a XOR z_b).
    """
    return (a[0] * b[0] + a[2] * b[2],
            a[1] * b[1] + a[3] * b[3],
            a[0] * b[2] + a[2] * b[0],
            a[1] * b[3] + a[3] * b[1])


def purify_available_unnormalized(inputs):
    """Fold available pairs, abort on rejection; empty means no output."""
    pairs = list(inputs)
    if not pairs:
        return (0, 0, 0, 0)
    return reduce(bilateral_cnot_accept, pairs[1:], tuple(pairs[0]))


def mean_map_independent(postswap_moments):
    """Exact mean-substate map for independent, possibly different inputs.

    Each input is (q,yZ,yX,yY), with y's already including the edge swap.
    Presence is represented separately from a zero correlator.  This map
    does not determine record-resolved concurrence or quality tails.
    """
    moments = list(postswap_moments)
    if not moments:
        return (0, 0, 0, 0)
    absent = _product(1 - q for q, _, _, _ in moments)
    az = _product(1 - q / 2 + yz / 2 for q, yz, _, _ in moments)
    bz = _product(1 - q / 2 - yz / 2 for q, yz, _, _ in moments)
    ax = _product(1 - q + (yx + yy) / 2 for q, _, yx, yy in moments)
    bx = _product(1 - q + (yx - yy) / 2 for q, _, yx, yy in moments)
    return (az + bz - 2 * absent, az - bz,
            ax + bx - 2 * absent, ax - bx)


def mean_map_iid(q, yz, yx, yy, branches):
    """The four candidate power polynomials, under the stated batch protocol."""
    if not isinstance(branches, int) or branches < 1:
        raise ValueError("branches must be a positive integer")
    absent = (1 - q) ** branches
    az = (1 - q / 2 + yz / 2) ** branches
    bz = (1 - q / 2 - yz / 2) ** branches
    ax = (1 - q + (yx + yy) / 2) ** branches
    bx = (1 - q + (yx - yy) / 2) ** branches
    return (az + bz - 2 * absent, az - bz,
            ax + bx - 2 * absent, ax - bx)


def bell_mean_step(q, mz, mx, my, edge_correlators, branches):
    """Corrected independent edge swapping followed by the ordinary batch map."""
    cz, cx, cy = edge_correlators
    return mean_map_iid(q, cz * mz, cx * mx, cy * my, branches)


def opposite_x_quarter_turn_probs(p):
    """Rx(+pi/2) on Alice, Rx(-pi/2) on Bob: Phi- <-> Psi-.

    This is an INPUT permutation.  Its character action is Z <-> Y,
    X fixed, with the Y=-YY convention.  The permutation is self-inverse.
    """
    return (p[0], p[1], p[3], p[2])


def dejmps_binary_unnormalized(a, b):
    """One binary DEJMPS step in the declared output frame (no undo rotation)."""
    return bilateral_cnot_accept(opposite_x_quarter_turn_probs(a),
                                opposite_x_quarter_turn_probs(b))


def sequential_dejmps_unnormalized(inputs):
    """Repeated binary DEJMPS; each accumulator is rotated again at each step.

    A singleton is passed unchanged.  This generally differs from rotating
    every original input once and applying the ordinary multi-input map.
    """
    pairs = list(inputs)
    if not pairs:
        return (0, 0, 0, 0)
    return reduce(dejmps_binary_unnormalized, pairs[1:], tuple(pairs[0]))


def sequential_dejmps_mean_map(postswap_moments):
    """Exact four-weight closure for the separately specified DEJMPS protocol.

    Independence and quality-independent order remain essential.  Four
    means still close, but the ordinary batch power polynomials do not
    directly apply to this repeated input-rotation convention.
    """
    active = (0, 0, 0, 0)
    empty = 1
    for moment in postswap_moments:
        q = moment[0]
        incoming = correlators_to_probabilities(*moment)
        both = dejmps_binary_unnormalized(active, incoming)
        active = tuple((1 - q) * old + empty * new + paired
                       for old, new, paired in zip(active, incoming, both))
        empty *= 1 - q
    return probabilities_to_correlators(active)


def rotated_batch_unnormalized(inputs, undo_output=False):
    """Rotate each original input once, then ordinary batch purification.

    With undo_output=True the retained frame is restored, including for
    a singleton.  This conjugated protocol composes differently from the
    standard un-restored binary DEJMPS protocol.
    """
    out = purify_available_unnormalized(
        opposite_x_quarter_turn_probs(p) for p in inputs)
    return opposite_x_quarter_turn_probs(out) if undo_output else out


def concurrence_of_normalized_bell_state(p):
    """Concurrence of ONE normalized conditional Bell-diagonal state."""
    if abs(float(sum(p) - 1)) > 1e-12:
        raise ValueError("A normalized conditional state is required")
    return max(0, 2 * max(p) - 1)


def weighted_concurrence_of_mean_substate(p):
    """q*C(sigma/q), NOT E[C(rho_record) 1_present] in general."""
    return max(0, 2 * max(p) - sum(p))
