"""Rational directed bounds for finite-depth endpoint tails, c=21/31.

No floating-point operation is used to certify a depth, a defect gap or a
probability bound. Decimal values in the JSON/CSV are only display values.
"""
from fractions import Fraction as F
from pathlib import Path
import csv
import json
import math

HERE = Path(__file__).resolve().parent
C = F(21, 31)
B = 3
GRID = 10**18
HB = F(62, 63)
HR = F(312, 313)


def ceil_grid(x):
    assert 0 <= x <= 1
    numerator = (x.numerator * GRID + x.denominator - 1) // x.denominator
    y = F(numerator, GRID)
    assert x <= y <= 1 and 0 <= y - x < F(1, GRID)
    return y


def equal_quality(y, count):
    plus, minus = (1 + y)**count, (1 - y)**count
    return (plus - minus)/(plus + minus)


def combine(a, b):
    return (a+b)/(1+a*b)


def support_step(u):
    return ceil_grid(equal_quality(C*u, B))


def defect_bound(cutoff_upper, layers, geometry):
    """Maximum over a single omitted input at each depth in the top layers.

    All other inputs are present; all surviving operations accept. Rounding
    follows monotone rational maps upwards. Symmetry removes position choices
    within any one level, but not the different depths of the missing input.
    """
    full = [cutoff_upper]
    for _ in range(layers-1):
        full.append(support_step(full[-1]))
    positions = []
    for missing_depth in range(layers):
        if geometry == "root4" and missing_depth == 0:
            w = ceil_grid(equal_quality(C*full[layers-1], 3))
        else:
            child_height = layers - missing_depth - 1
            w = ceil_grid(equal_quality(C*full[child_height], 2))
            # Body ancestors above the defective 3-input parent.
            end = layers if geometry == "bulk" else layers-1
            for child_height in range(child_height+1, end):
                other_two = equal_quality(C*full[child_height], 2)
                w = ceil_grid(combine(other_two, C*w))
            if geometry == "root4":
                other_three = equal_quality(C*full[layers-1], 3)
                w = ceil_grid(combine(other_three, C*w))
        positions.append(w)
    return max(positions), positions, full


def plain(v):
    if isinstance(v, F):
        return str(v)
    if isinstance(v, dict):
        return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [plain(x) for x in v]
    return v


def main():
    assert equal_quality(C*HB,3) == HB
    assert equal_quality(C*HB,4) == HR
    support = [F(1)]
    for _ in range(200):
        support.append(support_step(support[-1]))
        assert support[-1] <= support[-2]
        assert support[-1] >= HB
    s3 = ((1+C)**3+(1-C)**3)/8
    s4 = ((1+C)**4+(1-C)**4)/16
    assert s3 == F(571,961) and 0 < s4 < 1
    rows = []
    for geometry, endpoint in [("bulk",HB),("root4",HR)]:
        for layers in range(1,6):
            for depth in range(layers,201):
                base_depth = depth-layers
                bound, positions, full = defect_bound(support[base_depth],layers,geometry)
                if bound < endpoint:
                    break
            else:
                raise AssertionError("No certified finite depth found")
            if geometry == "bulk":
                n3 = (3**layers-1)//2
                n4 = 0
            else:
                n3 = 2*(3**(layers-1)-1)
                n4 = 1
            probability_upper = s3**n3*s4**n4
            # Recheck the succeeding 10 depths. Validity for every subsequent
            # depth is mathematical monotonicity, not this finite spot-check.
            for later in range(depth,min(depth+11,201)):
                later_bound,_,_ = defect_bound(support[later-layers],layers,geometry)
                assert later_bound <= bound < endpoint
            row = {
                "geometry":geometry,"top_layers_L":layers,
                "certified_total_depth_N":depth,"cutoff_body_depth":base_depth,
                "cutoff_quality_upper":support[base_depth],
                "full_subtree_upper_values":full,
                "single_defect_bounds_by_depth_0_to_Lminus1":positions,
                "max_single_defect_upper":bound,"endpoint":endpoint,
                "strict_defect_gap":endpoint-bound,
                "number_of_3input_modules":n3,"number_of_4input_modules":n4,
                "tail_probability_upper":probability_upper,
                "tail_probability_upper_display":float(probability_upper),
                "log10_probability_upper_display":math.log10(float(probability_upper)),
                "claim":"For every total depth n>=N, P(present,C>=endpoint)<=the exact rational upper bound.",
            }
            rows.append(row)
    report={
        "c":C,"body_branches":3,"root_degree":4,"grid_denominator":GRID,
        "rounding":"upwards after every monotone rational support/defect map",
        "depth_convention":"total depth n includes the optional 4-input root; it has depth-(n-1) body children",
        "s3":s3,"s4":s4,"body_endpoint":HB,"root_endpoint":HR,
        "rows":rows,
        "scope":"Declared available-input/all-success-abort instrument with independent subtrees and complete public herald records.",
        "not_claimed":"N is a sufficient depth, not the optimal first depth; these upper bounds are not actual tail estimates.",
    }
    (HERE/"finite_depth_endpoint_certificate.json").write_text(
        json.dumps(plain(report),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with (HERE/"finite_depth_endpoint_bounds.csv").open("w",newline="",encoding="utf-8") as fh:
        names=["geometry","top_layers_L","certified_total_depth_N","cutoff_body_depth",
               "max_single_defect_upper","endpoint","strict_defect_gap",
               "number_of_3input_modules","number_of_4input_modules",
               "tail_probability_upper","tail_probability_upper_display"]
        writer=csv.DictWriter(fh,fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:row[k] for k in names})
    print("All directed rational endpoint certificates passed.")
    for row in rows:
        print(row["geometry"],"L=",row["top_layers_L"],
              "N=",row["certified_total_depth_N"],
              "gap=",float(row["strict_defect_gap"]),
              "P <=",row["tail_probability_upper_display"])


if __name__ == "__main__":
    main()
