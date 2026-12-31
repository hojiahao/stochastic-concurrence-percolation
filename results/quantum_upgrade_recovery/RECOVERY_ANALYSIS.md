# Sequential recovery: exact axis and a certified asymptotic reversal

Date: 2026-12-31. This is a research result and proof package outside the formal manuscript. It does not claim bibliographic novelty, human expert approval, an optimal recovery protocol, or an exact recovery phase diagram.

## Scope and physical permissions

Keep the manuscript's independent, resource-disjoint child modules; aligned rank-two Bell-diagonal edge states; complete public herald record; ideal corrected swapping; and common target station `T`, whose distinct boundary registers allow the bilateral local gates. Each node has the same `b` labelled input positions under both rules. No fresh pair, input replacement, retry, hidden-label access or subset optimization is introduced.

The recovery rule skips absent inputs. A purification rejection consumes the two participating pairs and empties the accumulator; unconsumed inputs are then processed in their original order. The abort rule instead discards all remaining selected inputs after its first rejection. These are equal *preconfigured input* comparisons, not equal gate-count, elapsed-time or service-rate comparisons.

## 1. Exact recovery map and axis

Let `y=c*m` be the unconditional incoming mean after the independent edge, and let `(A_j,B_j)` be the accumulator moments after `j` of the node's inputs, starting at `(0,0)`. Independence of each unused input gives

\[
A_{j+1}=(1-3q/2)A_j+q+yB_j/2,
\qquad
B_{j+1}=(1-q/2)B_j+y(1-A_j/2).
\]

Thus `(Q_rec,M_rec)=(A_b,B_b)`. This agrees exactly with the existing `src/protocol_variants.py::sequential_moment_step`. It uses the same full-record conditional quality as the main manuscript; absence and a present separable state remain distinct.

On `m=0`, the axis map is

\[
f_b^{\rm rec}(q)=\frac23[1-(1-3q/2)^b].
\]

For `b>=2` its only fixed points in `[0,1]` are `0` and `2/3`. With `t=1-3q/2`, the axis iteration is exactly `t_{n+1}=t_n^b`; hence every positive physical axis starting point converges to `2/3`. This is an axis statement, not yet a theorem about positive-quality trajectories.

At `(2/3,0)` the Jacobian is diagonal. Its axis derivative is zero, and its transverse multiplier is

\[
L_b^{\rm rec}(c)=c\left[2-(2/3)^{b-1}\right].
\]

Indeed, after the first within-node input the axis accumulator has availability `2/3`. If `l_j` is the coefficient of `y` in its mean, `l_1=1` and `l_{j+1}=(2/3)l_j+2/3`, which solves to `l_j=2-(2/3)^{j-1}`.

The local multiplier-one candidate is therefore

\[
c_{\rm lin}^{\rm rec}(b)=[2-(2/3)^{b-1}]^{-1}.
\]

For `b=6`, this is `243/454`, approximately `0.53524229075`. No assertion that this candidate is the exact global threshold is made. At equality linearization is inconclusive. The formulas are an application of the existing sequential/Fitch kernel and should not be advertised as a new local fusion rule.

## 2. Global recovery extinction through c=267/500

**Certified statement.** For `b=6`, every `0<=c<=267/500` and every physical initial moment state `0<=m_0<=q_0<=1`, the sequential-recovery trajectory has `m_n -> 0`. Except for the trivial empty state, availability is captured after finitely many steps in

\[
J=[333/500,4/5].
\]

Once captured,

\[
m_{n+1}\le(1999/2000)m_n.
\]

The proof does not equate a local multiplier with a global phase boundary.

Write `w=(c*m)^2` and `M_rec=c*m*R(q,w)`. At six inputs,

\[
Q_{\rm rec}=f_6^{\rm rec}(q)
+\frac{w}{32}\left(263q^4-888q^3+1200q^2-800q+240
+(-53q^2+108q-60)w+w^2\right),
\]

\[
R=6-15q+25q^2-\frac{105}{4}q^3+\frac{123}{8}q^4-\frac{61}{16}q^5
+\left(-5+\frac{45}{4}q-\frac{39}{4}q^2+\frac{25}{8}q^3\right)w
+\left(\frac38-\frac{5}{16}q\right)w^2.
\]

Set `c0=267/500`, substitute `w=c0^2*q^2*z`, `0<=z<=1`, and use exact tensor-Bernstein bounds. The complete root arrays, split paths and exact margins are in `recovery_extinction_certificate.json`.

| Polynomial inequality | Domain | Degree | Certificate |
|---|---|---|---|
| `(Q-f)/w > 0`, continuously extended at `w=0` | `q,z in [0,1]` | `(4,2)` | one box |
| `4/5-Q > 0` | `q,z in [0,1]` | `(6,3)` | split `q` once at `1/2` |
| `R>0` | `q in J`, `z in [0,1]` | `(5,2)` | one box |
| `1-1/2000-c0*R > 0` | `q in J`, `z in [0,1]` | `(5,2)` | one box |
| `f(q)/q-1-1/2000 > 0` | `q in [0,333/500]` | `5` | one box |

The first two inequalities give `Q>=f(q)` and an upper bound `q<=4/5` after one step. On the strip, `f(q)` has its minimum at an endpoint, since `f'(q)=6(1-3q/2)^5` changes sign only at `2/3`; both endpoint values exceed `333/500`. Below the strip, availability grows by a factor exceeding `2001/2000` until it enters. This proves finite capture and invariance.

The fourth inequality then gives strict uniform mean contraction. For every smaller `c`, use `z=(c*m/(c0*q))^2`; the same `Q` and `R` bounds apply, and `c*R<=c0*R` because `R>0`. The case `c=0` has zero output mean directly. The empty state stays empty.

The conservative contraction margin is not an estimated critical exponent. This proof includes arbitrary physical moment initial states, not only the perfect boundary.

## 3. Abort persists at exactly the same c

**Certified statement.** For the original available-input abort rule, `b=6`, `c=267/500`, and perfect boundary `(q_0,m_0)=(1,1)`,

\[
\inf_{n\ge0}m_n>3/100.
\]

Let `F` be the exact abort moment map. Define a rational rectangle `B` with centre and coordinate radii

\[
x_0=(0.5071460364747363,\;0.0465991307257153),
\qquad r=(10^{-7},10^{-6}).
\]

All displayed terminating decimals are exact rationals. The certificate proves `F^2(B)` lies strictly inside `B`, and `F(B)` has mean greater than `3/100`. It does not assume existence or convergence to a numerically observed cycle.

For every point of `B`, interval evaluation of the exact chain-rule Jacobian bounds the absolute entries of `D(F^2)` by

\[
\begin{pmatrix}
0.78626&0.00801\\
0.01135&0.99409
\end{pmatrix}.
\]

Also `|F^2(x0)-x0|` is smaller than `10^-15` in each coordinate. Applying these bounds to the coordinate radii gives self-mapping margins greater than `10^-8` and `4*10^-9`. The exact underlying intervals and stronger margins are saved in `abort_persistence_certificate.json`.

From the perfect boundary, 4096 steps of centred mean-value interval propagation, rounded outward on a rational grid of denominator `10^300`, give

\[
q_{4096}\in(0.5071460383,0.5071460385),
\qquad
m_{4096}\in(0.0465991795,0.0465991797).
\]

This enclosure lies in `B`. Every preceding interval has mean greater than `3/100`; the two alternating invariant enclosures do as well. Together these facts establish the positive uniform lower bound for the infinite orbit. This is a finite certificate of an infinite-time assertion, not treating a finite trajectory as asymptotic evidence.

## 4. The asymptotic reversal and its quantifiers

The two results imply, at one fixed and shared parameter point,

\[
m_n^{\rm rec}\to0,
\qquad
\inf_n m_n^{\rm abort}>3/100,
\qquad (b,c)=(6,267/500).
\]

Recovery is at least as good as abort on the *same one-module input law*, yet the recursively generated input laws differ and their asymptotic phases can be opposite. This strengthens the earlier finite-depth reversal into an extinction-versus-persistence statement. It does not mean abort is globally optimal, or superior under normalized gate, time or resource cost.

What has and has not been proved:

- **Proved:** recovery extinction on the entire physical moment state space for six inputs and `c<=267/500`.
- **Proved:** abort perfect-boundary persistence at `b=6,c=267/500`.
- **Proved by combining them:** the single-module nonnegative-output ordering does not imply an asymptotic tree phase ordering.
- **Not proved:** `243/454` is the exact global recovery threshold, including its critical equality.
- **Not proved:** a nonempty interval of asymptotic phase reversal, although the strict abort invariant-box inequalities are locally robust.
- **Not proved:** every `b>=6` exhibits the reversal. The local candidate's dependence on `b` does not establish this; abort availability attractors, global capture and both phase bounds would need analysis at each branch number or a genuinely uniform proof.
- **Not proved:** the effects survive arbitrary Bell noise, finite coherence, separated remote endpoints without common-`T` permissions, extra retries, optimized subsets or physical-time normalization.

These new certificates are not a bibliographic originality audit. The closest recursive reconstruction/Fitch results must still be compared at the statement and protocol level before claiming novelty.

## 5. Reproduction

From the project root:

```powershell
& 'C:\Users\hojiahao\.venv\Scripts\python.exe' -X utf8 results/quantum_upgrade_recovery/recovery_extinction_certificate.py
& 'C:\Users\hojiahao\.venv\Scripts\python.exe' -X utf8 results/quantum_upgrade_recovery/abort_persistence_certificate.py
```

The recovery script reuses the existing exact Bernstein helper and verifies its polynomials against the existing recovery implementation. The abort script uses standard-library rational arithmetic and a centred mean-value interval enclosure; no floating-point result enters its inequalities. The current abort proof takes approximately 38 seconds on the available CPU. No GPU is needed.
