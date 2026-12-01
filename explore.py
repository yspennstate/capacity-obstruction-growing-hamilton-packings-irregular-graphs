#!/usr/bin/env python3
"""Reproducible, independent checks for this paper; no simulation proves a theorem."""
import argparse
from fractions import Fraction as F
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import random
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from scipy.stats import binom


def host(m):
    n, a, b = 16*m, 4*m, 12*m
    edges = [(u, v) for u in range(a) for v in range(a, n)]
    inside = {tuple(sorted((a+i, a+(i+j)%b)))
              for i in range(b) for j in range(1, 3*m+1)}
    edges += sorted(inside)
    return n, a, edges


def degrees(n, edges):
    d = [0]*n
    for u, v in edges:
        d[u] += 1
        d[v] += 1
    return d


def factor_milp(n, edges, k):
    rows, cols = [], []
    for j, (u, v) in enumerate(edges):
        rows.extend((u, v)); cols.extend((j, j))
    mat = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(edges))).tocsc()
    ans = milp(np.zeros(len(edges)), integrality=np.ones(len(edges)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(mat, k, k),
               options={'time_limit': 30})
    assert ans.status in (0, 2), ('undecided factor MILP', ans.message)
    if ans.status == 0:
        chosen = [e for e, x in zip(edges, ans.x) if x > .5]
        assert degrees(n, chosen) == [k]*n
        return True
    return False


def exact_checks():
    # Check the identity by independent edge counting on EVERY labeled simple
    # graph up to five vertices, every independent A, and every regular F <= G.
    checks, graphs, sharp = 0, 0, []
    odd_witness = None
    for n in range(3, 6):
        all_edges = list(combinations(range(n), 2)); M = len(all_edges)
        edge_sets = [[e for j, e in enumerate(all_edges) if mask >> j & 1]
                     for mask in range(1 << M)]
        deg = [degrees(n, es) for es in edge_sets]
        regular = [(mask, ds[0]) for mask, ds in enumerate(deg)
                   if len(set(ds)) == 1]
        hcycles = []
        for perm in permutations(range(1, n)):
            if perm[0] > perm[-1]: continue
            seq = (0,) + perm
            es = {tuple(sorted((seq[i], seq[(i+1)%n]))) for i in range(n)}
            hcycles.append(sum(1 << all_edges.index(e) for e in es))
        for gmask, es in enumerate(edge_sets):
            graphs += 1
            contained = [(fmask, k) for fmask, k in regular if fmask & gmask == fmask]
            for amask in range(1 << n):
                A = {v for v in range(n) if amask >> v & 1}
                if any(u in A and v in A for u, v in es): continue
                B = set(range(n)) - A
                eb = sum(u in B and v in B for u, v in es)
                for fmask, k in contained:
                    fes = edge_sets[fmask]
                    df = deg[fmask]
                    eaf = sum(u in A and v in A for u, v in fes)
                    ebf = sum(u in B and v in B for u, v in fes)
                    assert sum(df[v] for v in B)-sum(df[v] for v in A) == 2*(ebf-eaf)
                    assert k*(len(B)-len(A)) <= 2*eb
                    checks += 1
                    if k and len(B) > len(A) and k*(len(B)-len(A)) == 2*eb:
                        sharp.append((n, gmask, amask, k))
            # An odd-n packing need not imply minimum degree k.
            if n == 5 and min(deg[gmask]) == 2 and odd_witness is None:
                for c in hcycles:
                    if c & gmask != c: continue
                    rem = gmask ^ c
                    rem_edges = [e for j, e in enumerate(all_edges) if rem >> j & 1]
                    matching = next(((e, f) for e, f in combinations(rem_edges, 2)
                                     if len(set(e+f)) == 4), None)
                    if matching:
                        odd_witness = {'n': n, 'edges': es, 'k': 3,
                                       'cycle_mask': c, 'matching': matching,
                                       'minimum_degree': 2}
                        break
    assert odd_witness is not None
    # Non-Hamiltonian 2-factor: factor existence alone is insufficient.
    two_triangles = [(0,1),(1,2),(0,2),(3,4),(4,5),(3,5)]
    assert degrees(6, two_triangles) == [2]*6
    return {'graphs': graphs, 'capacity_factor_checks': checks,
            'sharp_positive_instances': len(sharp),
            'odd_n_warning_witness': odd_witness,
            'nonhamiltonian_2factor': two_triangles}


def quantitative_checks():
    rho, lam = F(9,10), F(19,18)
    assert rho*lam == F(19,20)
    eta_lower, eta_upper = F(1,19), F(1,19)
    assert lam*eta_lower**2/2 == F(1,684)
    assert F(19,40)*eta_upper**2/(2+eta_upper) == F(1,1560)
    assert F(1,1560)*F(1,2) == F(1,3120)
    assert F(19,18)*F(1,8)/F(5,8) == F(19,90)
    assert F(9,16)/F(5,8) == rho
    assert F(1368,684) == 2
    for m in range(1, 33):
        n, a, es = host(m); ds = degrees(n, es)
        assert a == 4*m and n-a == 12*m
        assert ds[:a] == [12*m]*a
        assert ds[a:] == [10*m]*(12*m)
        assert len(es) == 84*m*m
        eb = sum(u >= a and v >= a for u, v in es)
        assert eb == 36*m*m
        assert F(2*eb, n-2*a) == 9*m
        # Even k cycles: after j < k/2 removals, Dirac still applies.
        # Odd k: after (k-1)/2 cycles the residual still has a Hamilton cycle.
        for k in range(1, 2*m+1):
            for j in range(k//2):
                assert 10*m-2*j >= n/2
            if k % 2: assert 10*m-(k-1) >= n/2
    tails = []
    # Exact binomial tails independently check the finite probability bounds,
    # including k=1 and both odd and even k. Bounds may be vacuous at small k.
    for m in (1,2,4,8,16,32):
        n, a, es = host(m)
        for k in sorted({1, min(2,2*m), m, 2*m}):
            p = float(F(19*k,180*m))
            low = binom.cdf(k-1, 10*m, p)
            low_bound = math.exp(-k/684)
            threshold = k*(n-2*a)//2
            high = binom.sf(threshold-1,36*m*m,p)
            high_bound = math.exp(-k*n/3120)
            assert low <= low_bound + 1e-13
            assert high <= high_bound + 1e-13
            tails.append({'m':m, 'k':k, 'degree_tail':float(low),
                          'degree_bound':low_bound, 'capacity_tail':float(high),
                          'capacity_bound':high_bound})
    return {'rho':str(rho), 'lambda':str(lam), 'degree_exponent':'k/684',
            'capacity_exponent':'kn/3120', 'exact_binomial_tail_cases':tails}


def factor_checks():
    out = []
    for m in (1, 2):
        n, a, es = host(m)
        # Audit BOTH parities: on even n a perfect matching plus cycles is k-regular.
        for k in (2, 2*m, 9*m+1, 10*m):
            feasible = factor_milp(n,es,k)
            if k <= 2*m: assert feasible
            if k > 9*m: assert not feasible
            out.append({'m':m,'n':n,'k':k,'kfactor':feasible})
    # Tiny version with the same part ratios: complete tripartite K_{2,3,3}.
    es = [(u,v) for u,v in combinations(range(8),2)
          if (u//1 < 2 and v >= 2) or (2 <= u < 5 <= v)]
    assert min(degrees(8,es)) == 5
    assert factor_milp(8,es,4)
    assert not factor_milp(8,es,5)
    out.append({'host':'K_2_3_3','n':8,'minimum_degree':5,
                '4factor':True,'5factor':False})
    return out


def process_samples(seed=291, trials=20):
    rng = random.Random(seed); out = []
    # Only capacity certificates are measured: no unsupported claim that a
    # packing exists when this necessary condition passes.
    for m in (4,16,64):
        n,a,es = host(m)
        for k in (max(2,2*(m//2)),2*m-1,2*m):
            results = []
            for _ in range(trials):
                order = es.copy(); rng.shuffle(order)
                ds = [0]*n; num_low = n; eb = 0
                for t,(u,v) in enumerate(order,1):
                    for w in (u,v):
                        ds[w] += 1
                        if ds[w] == k: num_low -= 1
                    eb += int(u >= a and v >= a)
                    if not num_low:
                        results.append({'time':t,'twice_internal':2*eb,
                                        'required':k*(n-2*a),
                                        'capacity_obstruction':2*eb < k*(n-2*a)})
                        break
                assert len(results) == _+1
            out.append({'n':n,'k':k,'trials':trials,
                        'obstructions':sum(r['capacity_obstruction'] for r in results),
                        'samples':results})
    return {'seed':seed,'groups':out}


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default='checks.json')
    parser.add_argument('--trials',type=int,default=20); args=parser.parse_args()
    report={'exact':exact_checks(), 'quantitative':quantitative_checks(),
            'factors':factor_checks(), 'process':process_samples(trials=args.trials)}
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'output':args.output,'exact':report['exact'],
                      'factor_cases':report['factors'],
                      'process':[{key:g[key] for key in ('n','k','trials','obstructions')}
                                 for g in report['process']['groups']]},indent=2))

if __name__ == '__main__': main()
