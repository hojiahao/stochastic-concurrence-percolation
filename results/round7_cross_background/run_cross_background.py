"""Matched local rules on actual b=5 and b=6 perfect-boundary trajectories.

Deep trajectories use 80-decimal-digit two-moment recursions. Only depth-0/1
input laws are expanded with exact Fraction arithmetic. No deep quality tails
are inferred from two moments. Both local probes have six labelled input slots;
r=5 ignores label six before observing any herald. Rank-2, independent children,
all-available merging, first-failure abort, no retries or quality selection.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import csv
import json
import time
import mpmath as mp

mp.mp.dps = 80
OUT = Path(__file__).resolve().parent
CS = (F(27, 50), F(11, 20), F(111, 200))
DEPTHS = (0, 1, 2, 8, 31, 32, 127, 128)


def step(q, m, c, r):
    """Stable polynomial, valid over rationals and arbitrary-precision reals."""
    a, t = 1-q/2, c*m/2
    even = sum(comb(r, j)*a**(r-j)*t**j for j in range(0, r+1, 2))
    odd = sum(comb(r, j)*a**(r-j)*t**j for j in range(1, r+1, 2))
    return 2*even-2*(1-q)**r, 2*odd


def operations(q, m, c, r):
    """An operation at next labelled input requires a surviving prefix."""
    return q*sum(step(q, m, c, j)[0] for j in range(1, r))


def operations_binomial(q, m, c, r):
    """Independent sum over the number of available inputs and prefix sizes."""
    if q == 0:
        return q
    u = c*m/q
    return sum(comb(r, n)*q**n*(1-q)**(r-n)*sum(
        ((1+u)**j+(1-u)**j)/2**j for j in range(1, n))
        for n in range(2, r+1))


def exact_configuration(xs, c):
    """Enumerate actual first-failure records, counting only executed gates."""
    available = [c*x for x in xs if x is not None]
    if not available:
        return {None: F(1)}, F(0), F(0), F(0), 1
    output = defaultdict(F)
    reach, quality = F(1), available[0]
    op_count, touched, discarded = F(0), F(0), F(0)
    records = 1
    for j, fresh in enumerate(available[1:], start=1):
        success = (1+quality*fresh)/2
        fail = reach*(1-success)
        if fail:
            output[None] += fail
            op_count += fail*j
            touched += fail*(j+1)
            discarded += fail*(len(available)-j-1)
            records += 1
        reach *= success
        quality = (quality+fresh)/(1+quality*fresh)
    output[quality] += reach
    op_count += reach*(len(available)-1)
    touched += reach*len(available)
    assert sum(output.values(), F(0)) == 1
    return dict(output), op_count, touched, discarded, records


def exact_probe(law, c, r):
    """Common six-input configuration space, including preignored input 6."""
    out = defaultdict(F)
    op_count, touched, discarded = F(0), F(0), F(0)
    configs = paths = 0
    for config in product(tuple(law.items()), repeat=6):
        weight = F(1)
        for _, p in config:
            weight *= p
        if not weight:
            continue
        configs += 1
        result, ops, used, unused, records = exact_configuration(
            tuple(x for x, _ in config[:r]), c)
        paths += records
        for x, p in result.items():
            out[x] += weight*p
        op_count += weight*ops
        touched += weight*used
        discarded += weight*unused
    assert sum(out.values(), F(0)) == 1
    return dict(out), op_count, touched, discarded, configs, paths


def moments(law):
    return (sum((p for x, p in law.items() if x is not None), F(0)),
            sum((p*x for x, p in law.items() if x is not None), F(0)))


def number(x):
    return mp.mpf(x.numerator)/x.denominator if isinstance(x, F) else mp.mpf(x)


def show(x):
    return mp.nstr(x, 60) if isinstance(x, mp.mpf) else str(x)


def write_csv(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: show(v) for k, v in row.items()} for row in rows)


def main():
    started = time.perf_counter()
    probes, local, cross, exact = [], [], [], []
    max_residual = mp.mpf(0)
    configs_total = paths_total = 0
    exact_laws = []
    for cf in CS:
        c = number(cf)
        trajectories = {}
        for b in (5, 6):
            states = [(mp.mpf(1), mp.mpf(1))]
            for _ in range(max(DEPTHS)+1):
                states.append(step(*states[-1], c, b))
            trajectories[b] = states
        for depth in DEPTHS:
            matrix = {}
            for b in (5, 6):
                q, m = trajectories[b][depth]
                for r in (5, 6):
                    Q, M = step(q, m, c, r)
                    ops = operations(q, m, c, r)
                    residual = abs(ops-operations_binomial(q, m, c, r))
                    max_residual = max(max_residual, residual)
                    assert residual < mp.mpf('1e-70')
                    touched = 1-(1-q)**r+ops
                    unused = r*q-touched
                    assert 0 <= M <= Q <= 1 and unused >= 0
                    probes.append(dict(c=cf, depth=depth, background_b=b,
                        probe_r=r, q=q, m=m, conditional_mean=m/q,
                        output_q=Q, output_m=M, purification_operations=ops,
                        configured_slots=6, expected_available_configured=6*q,
                        expected_selected_available=r*q,
                        ignored_available=(6-r)*q, inputs_touched=touched,
                        unused_discarded_after_abort=unused,
                        destroyed_by_operations=touched-Q))
                    matrix[b, r] = (Q, M, ops)
                Q5, M5, K5 = matrix[b, 5]
                Q6, M6, K6 = matrix[b, 6]
                terms = (-q*M5/2, c*m*Q5/2, c*m*(1-q)**5)
                residual = abs(M6-M5-sum(terms))
                op_residual = abs(K6-K5-q*Q5)
                max_residual = max(max_residual, residual, op_residual)
                assert residual < mp.mpf('1e-70')
                assert op_residual < mp.mpf('1e-70')
                local.append(dict(c=cf, depth=depth, background_b=b,
                    q=q, m=m, M5=M5, M6=M6, delta_M=M6-M5,
                    loss_of_accumulator=-q*M5/2,
                    accepted_input_quality=c*m*Q5/2,
                    singleton_rescue=c*m*(1-q)**5,
                    operations5=K5, operations6=K6,
                    extra_operations=K6-K5,
                    weak_quality_multiplier_ratio=mp.mpf(6)/5*(1-q/2),
                    identity_residual=residual))
            m55, m56 = matrix[5, 5][1], matrix[5, 6][1]
            m65, m66 = matrix[6, 5][1], matrix[6, 6][1]
            delta = m66-m55
            a5, a6 = m56-m55, m66-m65
            b5, b6 = m65-m55, m66-m56
            residual = max(abs(delta-a5-b6), abs(delta-b5-a6),
                           abs((a6-a5)-(b6-b5)))
            max_residual = max(max_residual, residual)
            assert residual < mp.mpf('1e-70')
            cross.append(dict(c=cf, depth=depth,
                q_background5=trajectories[5][depth][0],
                m_background5=trajectories[5][depth][1],
                q_background6=trajectories[6][depth][0],
                m_background6=trajectories[6][depth][1],
                M_r5_background5=m55, M_r6_background5=m56,
                M_r5_background6=m65, M_r6_background6=m66,
                actual_next_depth_difference=delta,
                arity_effect_background5=a5, background_effect_rule6=b6,
                background_effect_rule5=b5, arity_effect_background6=a6,
                interaction=a6-a5, identity_residual=residual))

        # Full shallow herald-state laws: before the probe, depth 0 or depth 1.
        for b in (5, 6):
            law = {F(1): F(1)}
            for depth in (0, 1):
                qf, mf = moments(law)
                assert abs(number(qf)-trajectories[b][depth][0]) < mp.mpf('1e-70')
                assert abs(number(mf)-trajectories[b][depth][1]) < mp.mpf('1e-70')
                next_law = None
                for r in (5, 6):
                    result, ops, touched, unused, configs, paths = exact_probe(law, cf, r)
                    Q, M = moments(result)
                    assert (Q, M) == step(qf, mf, cf, r)
                    assert ops == operations(qf, mf, cf, r)
                    assert ops == operations_binomial(qf, mf, cf, r)
                    assert touched == 1-(1-qf)**r+ops
                    assert unused == r*qf-touched
                    q5, m5 = step(qf, mf, cf, 5)
                    q6, m6 = step(qf, mf, cf, 6)
                    assert m6-m5 == -qf*m5/2+cf*mf*q5/2+cf*mf*(1-qf)**5
                    configs_total += configs
                    paths_total += paths
                    exact.append(dict(c=cf, depth=depth, background_b=b,
                        probe_r=r, input_atoms=len(law), output_atoms=len(result),
                        q=qf, m=mf, output_q=Q, output_m=M,
                        purification_operations=ops, inputs_touched=touched,
                        unused_discarded_after_abort=unused,
                        enumerated_six_input_configurations=configs,
                        terminal_record_paths=paths, exact_checks_passed=True))
                    exact_laws.append(dict(c=str(cf), depth=depth, background_b=b,
                        probe_r=r, retained_record='full module success/failure and child quality heralds',
                        output_distribution=[dict(quality='absent' if x is None else str(x),
                                                  probability=str(p)) for x, p in result.items()]))
                    if r == b:
                        next_law = result
                law = next_law
    write_csv('local_probes.csv', probes)
    write_csv('local_decomposition.csv', local)
    write_csv('cross_background_decomposition.csv', cross)
    write_csv('shallow_exact_checks.csv', exact)
    (OUT/'shallow_exact_distributions.json').write_text(
        json.dumps(exact_laws, indent=2), encoding='utf-8')
    sign_counts = {}
    for b in (5, 6):
        subset = [row for row in local if row['background_b'] == b]
        sign_counts[str(b)] = dict(positive=sum(row['delta_M'] > 0 for row in subset),
                                  negative=sum(row['delta_M'] < 0 for row in subset),
                                  zero=sum(row['delta_M'] == 0 for row in subset))
    audit = dict(arithmetic_precision_decimal_digits=mp.mp.dps,
        c_values=list(map(str, CS)), depths=list(DEPTHS),
        local_probe_rows=len(probes), local_decomposition_rows=len(local),
        cross_decomposition_rows=len(cross), exact_probe_cases=len(exact),
        exact_configurations=configs_total, exact_terminal_record_paths=paths_total,
        max_numerical_identity_residual=show(max_residual),
        local_sign_counts_by_background=sign_counts,
        actual_next_layer_positive_count=sum(row['actual_next_depth_difference'] > 0 for row in cross),
        actual_next_layer_negative_count=sum(row['actual_next_depth_difference'] < 0 for row in cross),
        runtime_seconds=time.perf_counter()-started,
        all_assertions_passed=True, deep_tail_probabilities_computed=False)
    (OUT/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
