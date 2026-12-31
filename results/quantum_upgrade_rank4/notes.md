# Rank-four closure: physical and algebraic verification

This is a protocol audit and an extension of the computational representation.
It does not establish originality, a new Bell-diagonal phase diagram, or a
network-resource advantage.  The formal manuscript was not modified.

## Definitions and the quantity that closes

Fix the Bell basis order
\[
(\Phi^+,\Psi^+,\Phi^-,\Psi^-),\qquad j=x+2z.
\]
For a random public record \(H\), let \(\rho_H\) be the conditional output
state when a pair exists.  Define the unnormalized mean substate
\[
\sigma=\mathbb E[\rho_H\mathbf1_{\rm present}],\qquad
q=\operatorname{Tr}\sigma,
\quad(m_Z,m_X,m_Y)=
(\operatorname{Tr}\sigma ZZ,\operatorname{Tr}\sigma XX,
-\operatorname{Tr}\sigma YY).
\]
The signs of these characters on the four Bell states are
\[
Z=(+,-,+,-),\quad X=(+,+,-,-),\quad Y=(+,-,-,+).
\]
Thus the four unnormalized Bell weights are
\[
(p_0,p_1,p_2,p_3)=\tfrac14
(q+m_Z+m_X+m_Y,\ q-m_Z+m_X-m_Y,
q+m_Z-m_X-m_Y,\ q-m_Z-m_X+m_Y).
\]
They are nonnegative in the physical Bell tetrahedron and sum to \(q\).
An absent pair and a present pair with zero correlator remain distinct.
In general \(m_Z\) is a signed observable, not concurrence.

Corrected Bell swapping XORs the labels \((x,z)\).  Therefore independent
Bell-diagonal inputs multiply all three characters.  For an edge with
normalized characters \((c_Z,c_X,c_Y)\), the swapped child moments are
\[
(q,y_Z,y_X,y_Y)=(q,c_Zm_Z,c_Xm_X,c_Ym_Y).
\]
The minus sign in the definition of \(m_Y\) is important for this simple
multiplicative convention.

## Exact ordinary bilateral-CNOT batch map

The physical protocol is fixed as follows.  Missing inputs are skipped.
The first available pair is the retained control; each further available
pair is consumed as a target.  On each side perform control-to-target
CNOT and measure the target in the computational basis.  Accept targets
00 or 11.  At the first rejection discard the module's output, with no
retry or salvage.  An available singleton passes unchanged.

For two independent normalized or subnormalized Bell weight vectors
\(a,b\), the accepted unnormalized retained weights are
\[
F_2(a,b)=
(a_0b_0+a_2b_2,\ a_1b_1+a_3b_3,
a_0b_2+a_2b_0,\ a_1b_3+a_3b_1).
\]
The corresponding label map accepts iff \(x_a=x_b\), retaining
\((x_a,z_a\oplus z_b)\).  Iterating accepts iff all available \(x\)'s
agree, retaining the common \(x\) and the XOR of all \(z\)'s.

For independent input slots, put
\[
r_i=1-q_i,\quad a_{i\pm}=(q_i\pm y_{Zi})/2,
\qquad d_{i\pm}=(y_{Xi}\pm y_{Yi})/2.
\]
Summing over absent slots and the two possible common \(x\)'s gives
\[
\begin{aligned}
Q&=\prod_i(r_i+a_{i+})+\prod_i(r_i+a_{i-})-2\prod_i r_i,\\
M_Z&=\prod_i(r_i+a_{i+})-\prod_i(r_i+a_{i-}),\\
M_X&=\prod_i(r_i+d_{i+})+\prod_i(r_i+d_{i-})-2\prod_i r_i,\\
M_Y&=\prod_i(r_i+d_{i+})-\prod_i(r_i+d_{i-}).
\end{aligned}
\]
The subtraction removes the empty-input event, counted once in each
product.  For iid slots this is precisely the proposed four-power map:
\[
\begin{aligned}
Q&=(1-q/2+y_Z/2)^b+(1-q/2-y_Z/2)^b-2(1-q)^b,\\
M_Z&=(1-q/2+y_Z/2)^b-(1-q/2-y_Z/2)^b,\\
M_X&=(1-q+(y_X+y_Y)/2)^b+(1-q+(y_X-y_Y)/2)^b-2(1-q)^b,\\
M_Y&=(1-q+(y_X+y_Y)/2)^b-(1-q+(y_X-y_Y)/2)^b.
\end{aligned}
\]
This derivation holds for every positive integer \(b\); symbolic event
enumeration independently checks \(b=1,2,3\).

The closure uses independent child ensembles and an order/selection rule
that does not depend on their hidden states or conditional quality.
Shared resources, correlated inputs, quality-based choice, or retry with
stored leftovers require a different state description.  Four mean
coordinates close because the unnormalized accepted quantum instrument
is multilinear, not because general Bell-diagonal entanglement is linear.

The original rank-two family embeds as
\((q,m_Z,m_X,m_Y)=(q,m,q,m)\) with edge characters \((c,1,c)\).
The output is exactly \((Q,M,Q,M)\), with \((Q,M)\) equal to the existing
rank-two recursion.  Exact rational checks cover \(b=1,2,3,5,6\).

## DEJMPS: input rotation, output frame, and repeated steps

The standard binary operation uses opposite local input rotations
\[
R_A=e^{-i\pi X/4},\qquad R_B=e^{+i\pi X/4}
\]
on both input pairs, then the bilateral CNOT and coincident-target test.
In the declared Bell order these rotations induce
\[
P(p_0,p_1,p_2,p_3)=(p_0,p_1,p_3,p_2),\qquad
P(m_Z,m_X,m_Y)=(m_Y,m_X,m_Z).
\]
No extra character sign occurs under this explicit convention.  Bell-ket
global phases are irrelevant.  The binary accepted map without an output
undo rotation is
\[
D_2(a,b)=F_2(Pa,Pb).
\]
These operations and the unequal-input update agree with Eqs. (2)--(8)
of [Deutsch et al., Phys. Rev. Lett. 77, 2818 (1996)](https://doi.org/10.1103/PhysRevLett.77.2818),
after translating their Bell order.  The audit concerns the entanglement
instrument only.

An input permutation cannot generally be replaced by an output
permutation: for \(a=(.6,.1,.2,.1)\), \(b=(.55,.05,.1,.3)\), ordinary
bilateral CNOT succeeds with probability **0.59**, whereas the DEJMPS
input rotations give **0.64**.  Output relabeling preserves trace.

For three inputs distinguish the following protocols.

1. **Once-rotated batch:** apply \(P\) to every original available input
   once, then \(F_b\).  This has the same batch power formula evaluated
   at permuted input characters.  A singleton is also rotated.
2. **Repeated standard binary DEJMPS:** apply \(D_2\) to the accumulator
   and each next input.  The accumulator is rotated again every time.
   A singleton is passed unchanged.  This is generally not the first
   protocol and does not use its power formula directly.
3. **Restored output frame at every binary step:** use
   \(P^{-1}F_2(Pa,Pb)\).  Composing these conjugated steps gives
   \(P^{-1}F_b(Pa_1,\ldots,Pa_k)\), including an unchanged singleton.
   The restoration is an actual specified frame correction, not a
   license to drop rotations from the next operation or edge model.

For the two inputs above and third input \((.45,.15,.25,.15)\), the
repeated standard protocol has success probability **0.332**, while the
once-rotated batch has **0.375**, both verified with full six-qubit
circuits.  Their output Bell weights are recorded exactly in audit.json.

Repeated standard DEJMPS still admits an exact four-weight *mean*
recursion for fixed independent input order.  With active accepted
substate \(a\), no-input-yet probability \(e\), incoming mean substate
\(p\), and its presence \(q\), update
\[
a'=(1-q)a+ep+D_2(a,p),\qquad e'=e(1-q),
\]
starting from \(a=0,e=1\).  Previously aborted mass is excluded.  This
separate recurrence was checked against absence-and-record enumeration.

## What four means do not determine

Let a public flag select, each with probability one half, the full-rank
conditional states
\[
a=(.9,.04,.03,.03),\qquad b=(.3,.25,.25,.2).
\]
Compare this record-resolved ensemble with the deterministic averaged
state \(\bar\lambda=(.6,.145,.14,.115)\).  Both have exactly
\[
(q,m_Z,m_X,m_Y)=(1,.48,.49,.43).
\]
The record-resolved expected concurrence is **0.4**, whereas concurrence
of the averaged state is **0.2**.  At concurrence threshold **0.6**, the
heralded record-resolved tail is **0.5**, whereas the deterministic
ensemble's tail is **0**.  The flag concerns a public conditional-state
record, not access to a hidden pure Bell component.

Thus the four-moment closure cannot replace the full record-resolved law
when claiming mean concurrence or certified quality tails.  Convexity
does give the lower bound
\[
\max(0,2\max_j p_j-q)
=qC(\sigma/q)
\leq \mathbb E[C(\rho_H)\mathbf1_{\rm present}],
\]
with the value defined as zero when \(q=0\).  Equality holds on the
appropriate rank-two cone but is not a general Bell-diagonal identity.
This example proves generic information loss; it does not assert that
these particular ensembles arise from the homogeneous tree boundary.

## Verification record and implementation

Command:

```powershell
& 'C:\Users\hojiahao\.venv\Scripts\python.exe' -X utf8 experiments/verify_bell_diagonal_closure.py
```

The independent quantum stage runs first.  It constructs the CNOT
matrices, opposite local rotations, computational target measurements,
Bell measurements, and Pauli feedforward directly, without the old
rank-two density-audit code.  It covers 64 two-pair inputs (pure Bell
basis and full-rank mixed states), 91 ordinary six-qubit inputs, eight
six-qubit repeated-DEJMPS inputs and eight once-rotated-batch inputs.
Heterogeneous absence and public-state ensembles are checked for one,
two, and three slots.  Symbolic enumeration checks all 5^b elementary
Bell/absence events for b=1,2,3.  Exact Fraction checks also verify the
rank-two embedding and the counterexamples above.

All **1,074 floating assertions** and **26 exact assertions** passed;
the maximum floating matrix/check residual was
**2.220446049250313e-15**.  Small numerical residuals are checks of the
stated circuits; the all-b closure follows from the label/product
derivation, not numerical extrapolation.

Files:

- `src/bell_diagonal_tree.py`: separately named ordinary and DEJMPS maps.
- `experiments/verify_bell_diagonal_closure.py`: reproducible independent
  matrix, symbolic, and exact-rational checks.
- `results/quantum_upgrade_rank4/audit.json`: machine-readable results.

No large parameter scan, Werner phase diagram, or new critical theorem
was attempted.  These CPU checks do not require a GPU.
