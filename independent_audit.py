#!/usr/bin/env python3
"""Independent this paper audit; Standalone verification script.

Run: python3 independent_audit.py --trials 6 --output independent_audit.txt
Requires numpy, scipy, sympy, mpmath. Seeded simulation is evidence, not proof.
Every process sample is an exact uniform ordering (or its prefix), not G(n,p)
conditioned informally on a hitting time. No factor solver substitutes for cycles.
"""
import argparse
from fractions import Fraction as Q
import hashlib
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import platform
import time

import mpmath as mp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom, hypergeom
import scipy
import sympy as sy


def edge(u, v):
    return (min(u, v), max(u, v))


def graph(m):
    """All unordered pairs, classified by circular distance, independently."""
    n, a, b = 16*m, 4*m, 12*m
    E = { (u, v) for u, v in combinations(range(n), 2)
          if (u < a <= v) or
          (a <= u and min(v-u, b-v+u) <= 3*m) }
    return n, a, E


def adjacency(n, E):
    G = [set() for _ in range(n)]
    for u, v in E:
        assert u < v
        G[u].add(v)
        G[v].add(u)
    return G


def constructive_dirac(G):
    """Extend a path, close it by a rotation, open toward an unused vertex.

    This implements Dirac's argument in polynomially many operations; it does
    not search permutations or use this paper's depth-first Hamilton routine.
    """
    n = len(G)
    assert n >= 3 and 2*min(map(len, G)) >= n
    P = [0]
    while True:
        used = set(P)
        candidates = G[P[-1]] - used
        if candidates:
            P.append(min(candidates))
            continue
        candidates = G[P[0]] - used
        if candidates:
            P.reverse()
            P.append(min(candidates))
            continue
        i = next(i for i in range(len(P)-1)
                 if P[i+1] in G[P[0]] and P[-1] in G[P[i]])
        C = P[:i+1] + P[:i:-1]
        assert len(set(C)) == len(P)
        assert all(C[(j+1) % len(C)] in G[C[j]] for j in range(len(C)))
        if len(C) == n:
            return C
        j, v = next((j, min(G[u]-used)) for j, u in enumerate(C) if G[u]-used)
        P = C[j+1:] + C[:j+1] + [v]


def packing_checks():
    cases = []
    witness_file = []
    for m in range(1, 13):
        n, a, E = graph(m)
        G = adjacency(n, E)
        assert list(map(len, G)) == [12*m]*a + [10*m]*(n-a)
        assert len(E) == 84*m*m
        assert sum(u >= a for u, v in E) == 36*m*m
        # One sequence of m disjoint cycles certifies all requested packings:
        # k=2q uses q cycles; k=2q+1 uses q cycles and half the next cycle.
        cycles = []
        for j in range(m):
            assert min(map(len, G)) == 10*m-2*j >= n//2
            C = constructive_dirac(G)
            CE = [edge(C[i], C[(i+1) % n]) for i in range(n)]
            assert len(set(CE)) == n and set(CE) <= E
            assert sum(u >= a for u, v in CE) == 8*m
            cycles.append(CE)
            for u, v in CE:
                G[u].remove(v)
                G[v].remove(u)
        for k in range(1, 2*m+1):
            chosen = [e for C in cycles[:k//2] for e in C]
            if k % 2:
                M = cycles[k//2][::2]
                assert len({v for e in M for v in e}) == n
                assert sum(u >= a for u, v in M) == 4*m
                chosen += M
            assert len(chosen) == len(set(chosen)) == n*k//2
            degrees = [0]*n
            for u, v in chosen:
                degrees[u] += 1
                degrees[v] += 1
            assert degrees == [k]*n
            assert 2*sum(u >= a for u, v in chosen) == k*8*m
        cases.append({'m':m, 'n':n, 'all_k_through':2*m, 'cycles_built':m})
        witness_file.append({'m':m, 'cycles':cycles})
    Path('evidence').mkdir(exist_ok=True)
    Path('evidence/independent_packing_witnesses.json').write_text(
        json.dumps(witness_file, separators=(',', ':'))+'\n')
    return cases


def exhaustive_capacity():
    total, sharp, hosts = 0, 0, 0
    # Enumerate regular F first, then all supergraphs G, then independent A.
    for n in (3, 4, 5):
        E = list(combinations(range(n), 2))
        full = (1 << len(E))-1
        hosts += 1 << len(E)
        for F in range(full+1):
            d = [0]*n
            for i, (u, v) in enumerate(E):
                if F >> i & 1:
                    d[u] += 1
                    d[v] += 1
            if len(set(d)) > 1:
                continue
            k = d[0]
            free, extra = full ^ F, full ^ F
            while True:
                G = F | extra
                for amask in range(1 << n):
                    isin = lambda v: bool(amask >> v & 1)
                    if any(G >> i & 1 and isin(u) and isin(v)
                           for i, (u, v) in enumerate(E)):
                        continue
                    a = bin(amask).count('1')
                    eb = sum(bool(G >> i & 1) and not isin(u) and not isin(v)
                             for i, (u, v) in enumerate(E))
                    fb = sum(bool(F >> i & 1) and not isin(u) and not isin(v)
                             for i, (u, v) in enumerate(E))
                    assert k*(n-2*a) == 2*fb <= 2*eb
                    total += 1
                    sharp += int(k > 0 and n > 2*a and k*(n-2*a) == 2*eb)
                if extra == 0:
                    break
                extra = (extra-1) & free
    assert (hosts, total, sharp) == (1096, 16902, 585)
    # Independently exhaust Hamilton cycles and matchings in K_{2,3,3}.
    E = [(u, v) for u, v in combinations(range(8), 2)
         if (u < 2 <= v) or (2 <= u < 5 <= v)]
    index = {e:i for i, e in enumerate(E)}
    cycles = []
    for order in permutations(range(1, 8)):
        if order[0] > order[-1]:
            continue
        P = (0,)+order
        CE = [edge(P[i], P[(i+1) % 8]) for i in range(8)]
        if all(e in index for e in CE):
            cycles.append(sum(1 << index[e] for e in CE))
    pairs = sum(not (c & d) for c, d in combinations(cycles, 2))
    # A 5-factor needs 10 internal edges; K233 has only 9.
    assert (len(cycles), pairs) == (252, 648)
    assert 5*(6-2)//2 > 9
    return {'labeled_hosts':hosts, 'factor_partition_checks':total,
            'positive_sharp_instances':sharp, 'K233_cycles':len(cycles),
            'K233_disjoint_pairs':pairs, 'K233_P5_impossible_by_exact_capacity':True}


def analytic_checks():
    u, d = sy.symbols('u d', positive=True)
    rate = (1+u)*sy.log(1+u)-u-u*u/(2+u)
    assert sy.simplify(sy.diff(rate,u,2) -
                      u*(u*u+6*u+4)/((1+u)*(2+u)**3)) == 0
    assert sy.limit(rate,u,0) == sy.limit(sy.diff(rate,u),u,0) == 0
    x = Q(19,18)
    assert x*(1-1/x)**2/2 == Q(1,684)
    assert Q(9,10)*x == Q(19,20)
    assert Q(19,40)*Q(1,19)**2/(2+Q(1,19)) == Q(1,1560)
    assert Q(1,1560)*Q(1,2) == Q(1,3120)
    assert x*Q(2,10) == Q(19,90)
    mp.mp.dps = 70
    critical = 1/(mp.mpf(1)/9-mp.log(mp.mpf(10)/9))
    assert mp.mpf('173.89503541390') < critical < mp.mpf('173.89503541392')
    # Explicit x for C=200 and arbitrarily close constants above C_*.
    refined = []
    for C in [critical*(1+mp.mpf('0.000001')), mp.mpf(174), mp.mpf(200)]:
        lo, hi = mp.mpf(1), mp.mpf(10)/9
        for _ in range(250):
            mid = (lo+hi)/2
            if C*(mid-1-mp.log(mid)) <= 1:
                lo = mid
            else:
                hi = mid
        choice = (hi+mp.mpf(10)/9)/2
        assert 1 < choice < mp.mpf(10)/9
        assert C*(choice-1-mp.log(choice)) > 1
        refined.append({'C':str(C), 'x':str(choice)})
    rho = ((1+d)*(3*d-1))/(4*d*d)
    assert sy.simplify(rho-(1-(1-d)**2/(4*d*d))) == 0
    variants = []
    for dd in [Q(501,1000), Q(3,5), Q(5,8), Q(3,4), Q(9,10), Q(999,1000)]:
        # n=4*q*l proves integrality and parity for every rational d=r/q.
        nn = 4*dd.denominator
        aa = int((1-dd)*nn/2)
        bb = nn-aa
        rr = int((3*dd-1)*nn/2)
        assert 0 < rr < bb and rr % 2 == 0
        assert aa+rr == dd*nn < bb
        assert bb-aa == dd*nn
        rh = Q(bb*rr,1)/(dd*nn)**2
        assert rh == 1-(1-dd)**2/(4*dd**2) and 0 < rh < 1
        # Direct circulant counts without complete-graph storage.
        for v in (0, bb//2, bb-1):
            nbr = {(v+j)%bb for j in range(1,rr//2+1)} | {
                (v-j)%bb for j in range(1,rr//2+1)}
            assert len(nbr) == rr and v not in nbr
        variants.append({'d':str(dd), 'n_multiple':nn, 'rho':str(rh)})
    return {'C_star':str(critical), 'quadratic_constants':'684, 1560, 3120',
            'refined_choices':refined, 'rational_density_variants':variants}


def concentration_checks():
    binomial_cases = []
    for m in [1, 2, 3, 10, 50, 256, 1024, 10000]:
        n, M, K = 16*m, 84*m*m, 36*m*m
        for k in sorted({1, 2*m-1, 2*m}):
            for x in (19/18, 21/19):
                p, T = x*k/(10*m), 4*m*k
                # Explicit logsumexp avoids degree-CDF underflow at large m.
                ld = float(logsumexp(binom.logpmf(np.arange(k),10*m,p)))
                lower = -k*(x-1-math.log(x))
                lq = float(binom.logsf(T-1,K,p))
                upper = -T*(math.log(1/(.9*x))-1+.9*x)
                assert ld <= lower+1e-8 and ld <= -k/684+1e-8
                if x == 19/18:
                    assert lq <= -k*n/3120+1e-8
                assert lq <= upper+1e-7
                # An underflowed survival function is replaced by a certified
                # geometric upper envelope, using decreasing PMF ratios.
                geo = None
                if not math.isfinite(lq):
                    ratio = (K-T)/(T+1)*p/(1-p)
                    assert 0 <= ratio < 1
                    geo = float(binom.logpmf(T,K,p)-math.log1p(-ratio))
                    assert geo <= upper+1e-6
                t = math.floor(p*M)
                xeff = (t/M)*(10*m)/k
                if xeff > 1:
                    hd = float(hypergeom.logcdf(k-1,M,10*m,t))
                    assert hd <= -k*(xeff-1-math.log(xeff))+1e-7
                    z = t*K/(M*T)
                    if M <= 210000:
                        hy = float(hypergeom.logsf(T-1,M,K,t))
                    else:
                        # scipy's hypergeom.logsf enumerates the support and
                        # can allocate billions of entries. Use a rigorous
                        # decreasing-ratio tail envelope instead at large M.
                        hr = (K-T)/(T+1)*(t-T)/(M-K-t+T+1)
                        assert 0 <= hr < 1
                        hy = float(hypergeom.logpmf(T,M,K,t)-math.log1p(-hr))
                        target_bound = -T*(math.log(1/z)-1+z)
                        if hy > target_bound:
                            # Near the mean the first-term geometric bound can
                            # exceed 1. Sum a finite prefix, bound only its tail.
                            stop = min(K,t,T+int(20*math.sqrt(T))+100)
                            vals = hypergeom.logpmf(np.arange(T,stop),M,K,t)
                            remratio = (K-stop)/(stop+1)*(t-stop)/(M-K-t+stop+1)
                            remainder = hypergeom.logpmf(stop,M,K,t)-math.log1p(-remratio)
                            hy = float(np.logaddexp(logsumexp(vals),remainder))
                    assert hy <= -T*(math.log(1/z)-1+z)+1e-6
                binomial_cases.append({'m':m,'k':k,'x':x,
                    'degree_log_tail':ld, 'degree_poisson_log_bound':lower,
                    'capacity_log_tail':lq if math.isfinite(lq) else 'underflow',
                    'capacity_log_bound':upper,'capacity_geometric_log_upper':geo})
    # Exhaust the hypergeometric MGF on small populations, using exact rationals.
    # E[a^X] <= (1+(t/M)(a-1))^K <= exp(K*t/M*(a-1)).
    exact = 0
    for M in range(1, 21):
        for K in range(M+1):
            for t in range(M+1):
                for a in (Q(1,2), Q(2), Q(3)):
                    mgf = sum(Q(math.comb(K,j)*math.comb(M-K,t-j),math.comb(M,t))*a**j
                              for j in range(max(0,t-(M-K)),min(K,t)+1))
                    rhs = (1+Q(t,M)*(a-1))**K
                    assert mgf <= rhs
                    exact += 1
    return {'binomial_and_fixed_index_hypergeometric_cases':binomial_cases,
            'exact_hypergeometric_mgf_cases':exact,
            'no_independence_of_hitting_time_degrees_assumed':True}


def tiny_exact_process():
    # Wheel with an independent hub A and 5-cycle B: n=6, M=10, rho=5/6.
    E = [(0,v) for v in range(1,6)] + [edge(v,1+v%5) for v in range(1,6)]
    M = len(E)
    rows = []
    for k in (1,2):
        mass, deficit = Q(0), Q(0)
        for mask in range(1,1<<M):
            S = [e for i,e in enumerate(E) if mask >> i & 1]
            G = adjacency(6,S)
            degrees = list(map(len,G))
            if min(degrees) < k:
                continue
            critical = sum(degrees[u] == k or degrees[v] == k for u,v in S)
            # Prefix set uniform; conditioned on it, final edge is uniform.
            weight = Q(critical,len(S)*math.comb(M,len(S)))
            mass += weight
            if 2*sum(u > 0 for u,v in S) < k*4:
                deficit += weight
        assert mass == 1 and deficit > 0
        rows.append({'n':6,'k':k,'hitting_event_total_mass':str(mass),
                     'exact_capacity_deficit_probability_at_tau':str(deficit)})
    return rows


def decode(m, ranks):
    """Bijective integer edge encoding; no dense host is stored for simulation."""
    a,b,cross = 4*m,12*m,48*m*m
    crossmask = ranks < cross
    dtype = np.uint16 if 16*m <= 65535 else np.uint32
    U,V = np.empty(len(ranks),dtype=dtype),np.empty(len(ranks),dtype=dtype)
    r = ranks[crossmask].astype(np.int64)
    U[crossmask], V[crossmask] = r//b,a+r%b
    r = ranks[~crossmask].astype(np.int64)-cross
    i,j = r//(3*m),r%(3*m)+1
    U[~crossmask], V[~crossmask] = a+i,a+(i+j)%b
    return U,V


def process_samples(seed, trials, max_m):
    rng = np.random.default_rng(seed)
    for m in (1,2,3):
        U,V = decode(m,np.arange(84*m*m,dtype=np.int64))
        assert {edge(int(u),int(v)) for u,v in zip(U,V)} == graph(m)[2]
    rows = []
    for m in [4,16,64,256,512,1024]:
        if m > max_m:
            continue
        n,M = 16*m,84*m*m
        targets = [2*m-1,2*m]
        samples = {k:[] for k in targets}
        for rep in range(trials):
            # Exact uniform ordering, retain a generous prefix. Full allocation
            # is 352MB at maximum default size, then most of it is discarded.
            order = rng.permutation(np.arange(M,dtype=np.int32))
            horizon = min(M,math.ceil(M*min(1.,2*(2*m)/(10*m)+2*math.log(n)/(10*m))))
            prefix = order[:horizon].copy()
            del order
            U,V = decode(m,prefix)
            def deg(t):
                return np.bincount(U[:t],minlength=n)+np.bincount(V[:t],minlength=n)
            assert min(deg(horizon)) >= max(targets)
            for k in targets:
                lo,hi = 0,horizon
                while lo+1 < hi:
                    mid = (lo+hi)//2
                    if min(deg(mid)) >= k:
                        hi = mid
                    else:
                        lo = mid
                dt = deg(hi)
                assert min(dt) == k and min(deg(hi-1)) < k
                inside = int(np.count_nonzero((U[:hi]>=4*m)&(V[:hi]>=4*m)))
                samples[k].append({'tau':hi,'tau_over_M':hi/M,
                    'min_degree_A':int(min(dt[:4*m])),'min_degree_B':int(min(dt[4*m:])),
                    'internal_B_edges':inside,'required_B_edges':4*m*k,
                    'capacity_ratio':inside/(4*m*k),'obstruction':inside < 4*m*k})
            del prefix,U,V
        for k in targets:
            row = {'n':n,'k':k,'k_over_log_n':k/math.log(n),'trials':trials,
                'obstructions':sum(s['obstruction'] for s in samples[k]),'samples':samples[k]}
            rows.append(row)
            print('MC',n,k,row['obstructions'],'/',trials,
                  'capacity range',min(s['capacity_ratio'] for s in samples[k]),
                  max(s['capacity_ratio'] for s in samples[k]),flush=True)
    return {'seed':seed,'method':'uniform ordering, binary search for exact minimum-degree hitting index',
            'groups':rows,'passing_capacity_is_not_a_Hamilton_packing_certificate':True}


def input_integrity():
    p = Path('evidence/input_manifest.json')
    if not p.exists():
        return 'manifest absent; standalone math audit still ran'
    manifest = json.loads(p.read_text())
    for filename, record in manifest.items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == record['sha256'], filename
    return {'unchanged_input_files':len(manifest)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--trials',type=int,default=6)
    ap.add_argument('--max-m',type=int,default=1024)
    ap.add_argument('--seed',type=int,default=2910430)
    ap.add_argument('--output',default='independent_audit.txt')
    args = ap.parse_args()
    start = time.monotonic()
    report = {'slug':'independent_audit_capacity_obstruction',
        'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__}
    for name, action in [('packing',packing_checks),('capacity',exhaustive_capacity),
                         ('analytic',analytic_checks),('concentration',concentration_checks),
                         ('tiny_exact_process',tiny_exact_process)]:
        report[name] = action()
        print(name,'PASS',flush=True)
    report['monte_carlo'] = process_samples(args.seed,args.trials,args.max_m)
    report['input_integrity'] = input_integrity()
    report['elapsed_seconds'] = time.monotonic()-start
    report['status'] = 'ALL ASSERTIONS PASSED'
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['status'],args.output,'seconds',report['elapsed_seconds'],flush=True)


if __name__ == '__main__':
    main()
