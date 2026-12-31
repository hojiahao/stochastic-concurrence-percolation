"""Independent tree-position and rational-bound audit; no author-code import."""
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import json

OUT=Path(__file__).resolve().parent
C=F(21,31)
GRID=10**18


def upper(x):
    result=F(-((-x.numerator*GRID)//x.denominator),GRID)
    assert x<=result<x+F(1,GRID) and result<=1
    return result


def merge(children):
    p=prod((1+C*x for x in children),start=F(1))
    n=prod((1-C*x for x in children),start=F(1))
    return (p-n)/(p+n)


def direct_tree(total_layers,root_degree,cutoff,missing,rounding):
    """Build the full labelled tree; remove the specified physical input edge."""
    def node(address):
        if len(address)==total_layers:
            return cutoff
        degree=root_degree if not address else 3
        children=[]
        for j in range(degree):
            edge=address+(j,)
            if edge!=missing:
                children.append(node(edge))
        value=merge(children)
        return upper(value) if rounding else value
    return node(())


def addresses(root_degree,parent_depth):
    for first in range(root_degree):
        for rest in product(range(3),repeat=parent_depth):
            yield (first,)+rest


def main():
    data=json.loads((OUT/'finite_depth_endpoint_certificate.json').read_text(encoding='utf-8'))
    assert F(data['c'])==C
    hb,hr=F(62,63),F(312,313)
    assert C*hb==F(2,3)
    assert merge([hb]*3)==hb and merge([hb]*4)==hr
    s3=(prod([1+C]*3)+prod([1-C]*3))/8
    s4=(prod([1+C]*4)+prod([1-C]*4))/16
    assert s3==F(data['s3'])==F(571,961)
    assert s4==F(data['s4'])==F(457601,923521)
    canonical=shallow_all=rounding_checks=0
    support=[F(1)]
    for _ in range(200):
        support.append(upper(merge([support[-1]]*3)))
        assert hb<=support[-1]<=support[-2]
    for row in data['rows']:
        L,N=row['top_layers_L'],row['certified_total_depth_N']
        root_degree=3 if row['geometry']=='bulk' else 4
        h=hb if root_degree==3 else hr
        assert row['cutoff_body_depth']==N-L
        cutoff=F(row['cutoff_quality_upper'])
        assert cutoff==support[N-L]
        declared=[F(v) for v in row['single_defect_bounds_by_depth_0_to_Lminus1']]
        assert len(declared)==L
        assert max(declared)==F(row['max_single_defect_upper'])<h
        assert h-max(declared)==F(row['strict_defect_gap'])
        for d in range(L):
            edge=(0,)*(d+1)
            rounded=direct_tree(L,root_degree,cutoff,edge,True)
            exact=direct_tree(L,root_degree,cutoff,edge,False)
            assert exact<=rounded==declared[d]<h
            canonical+=1
            if L<=3:
                for labelled_edge in addresses(root_degree,d):
                    assert direct_tree(L,root_degree,cutoff,labelled_edge,True)==declared[d]
                    shallow_all+=1
        expected_n3=sum(3**j for j in range(L)) if root_degree==3 else sum(4*3**j for j in range(L-1))
        expected_n4=int(root_degree==4)
        assert row['number_of_3input_modules']==expected_n3
        assert row['number_of_4input_modules']==expected_n4
        assert F(row['tail_probability_upper'])==s3**expected_n3*s4**expected_n4
        # Verify monotone dependence at distinct smaller cutoff values;
        # the all-n statement uses the analytic monotonicity proof in review.
        for reduced in (hb,(hb+cutoff)/2):
            for d in range(L):
                assert direct_tree(L,root_degree,reduced,(0,)*(d+1),True)<=declared[d]
                rounding_checks+=1
    result=dict(all_assertions_passed=True,certificate_rows=len(data['rows']),
        canonical_defect_positions=canonical,all_labelled_shallow_positions=shallow_all,
        additional_monotonicity_examples=rounding_checks,
        author_implementation_imported=False,arithmetic='Exact Fraction',
        limitation='All future depths follow analytic monotonicity, not the finite examples.')
    (OUT/'finite_depth_endpoint_independent_review.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
