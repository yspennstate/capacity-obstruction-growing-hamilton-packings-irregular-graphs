#!/usr/bin/env python3
"""Separate this paper audit. Does not import explore.py or its host generator."""
from fractions import Fraction as Q
from itertools import combinations, permutations
from pathlib import Path
import json
import math
import mpmath as mp
import sympy as sp
from scipy.stats import binom


def adjacency(m):
    # Independently construct via circular DISTANCE, not directed offsets.
    n = 16*m
    adj = [set() for _ in range(n)]
    for u,v in combinations(range(n),2):
        cross = (u < 4*m <= v)
        dist = min(v-u,12*m-(v-u)) if u >= 4*m else 0
        internal = u >= 4*m and 1 <= dist <= 3*m
        if cross or internal: adj[u].add(v); adj[v].add(u)
    return adj


def hamilton(adj):
    n=len(adj); path=[0]; unused=set(range(1,n))
    def dfs():
        if not unused: return 0 in adj[path[-1]]
        candidates=adj[path[-1]] & unused
        for v in sorted(candidates,key=lambda w:(len(adj[w]&unused),w)):
            if len(unused)==1 and 0 not in adj[v]: continue
            path.append(v); unused.remove(v)
            if dfs(): return True
            unused.add(v); path.pop()
        return False
    assert dfs()
    es=[tuple(sorted((path[i],path[(i+1)%n]))) for i in range(n)]
    assert len(set(es)) == n
    assert all(v in adj[u] for u,v in es)
    return es


def witness(m,k):
    adj=adjacency(m); n=len(adj); cycles=[]
    for _ in range(k//2):
        c=hamilton(adj); cycles.append(c)
        for u,v in c: adj[u].remove(v); adj[v].remove(u)
    matching=[]
    if k%2:
        c=hamilton(adj); matching=c[::2]
        assert len(set(v for e in matching for v in e)) == n
    used=[e for c in cycles for e in c]+matching
    assert len(used)==len(set(used))
    ds=[0]*n
    for u,v in used: ds[u]+=1; ds[v]+=1
    assert ds==[k]*n
    return {'m':m,'k':k,'cycles':cycles,'matching':matching}


def small_packing():
    # Exact Hamilton-cycle enumeration independent of any factor solver.
    n=8
    edges=[(u,v) for u,v in combinations(range(n),2)
           if (u<2<=v) or (2<=u<5<=v)]
    index={e:i for i,e in enumerate(edges)}; cycles=[]
    for perm in permutations(range(1,n)):
        if perm[0] > perm[-1]: continue
        path=(0,)+perm
        es=[tuple(sorted((path[i],path[(i+1)%n]))) for i in range(n)]
        if all(e in index for e in es):
            cycles.append(sum(1<<index[e] for e in es))
    full=(1<<len(edges))-1
    def perfect_matching(mask,remaining):
        if not remaining: return True
        u=min(remaining)
        for v in remaining-{u}:
            e=tuple(sorted((u,v)))
            if e in index and mask >> index[e] & 1:
                if perfect_matching(mask^(1<<index[e]),remaining-{u,v}): return True
        return False
    pairs=0; matchable=0; first=None
    for i,c in enumerate(cycles):
        for d in cycles[i+1:]:
            if c&d: continue
            pairs+=1
            if first is None: first=[c,d]
            if perfect_matching(full^(c|d),set(range(n))): matchable+=1
    assert pairs>0 and matchable==0
    return {'graph':'K_2_3_3','hamilton_cycles':len(cycles),
            'disjoint_cycle_pairs':pairs,'pairs_with_disjoint_perfect_matching':matchable,
            '4packing_witness_cycle_masks':first,'ordered_edges':edges}


def rates():
    u=sp.symbols('u',positive=True)
    h=(1+u)*sp.log(1+u)-u-u*u/(2+u)
    assert sp.simplify(sp.diff(h,u,2)-u*(u*u+6*u+4)/((1+u)*(2+u)**3))==0
    assert sp.limit(h,u,0)==0 and sp.limit(sp.diff(h,u),u,0)==0
    d=sp.symbols('d',positive=True)
    alpha=(1-d)/2; beta=(1+d)/2; s=(3*d-1)/2
    assert sp.simplify(beta-alpha-d)==0
    assert sp.simplify(beta*s/d**2-(1-(1-d)**2/(4*d**2)))==0
    # Exact main constants, independently recomputed in scale m=1.
    x=Q(19,18); p_per_k=x/10
    mean_internal_per_k=p_per_k*36
    target_per_k=4
    assert mean_internal_per_k/target_per_k==Q(19,20)
    delta1=1-1/x
    assert x*delta1**2/2==Q(1,684)
    delta2=Q(target_per_k,1)/mean_internal_per_k-1
    assert mean_internal_per_k*delta2**2/(2+delta2)==Q(1,195)
    assert Q(16,3120)==Q(1,195)
    mp.mp.dps=70
    f=lambda x:x-1-mp.log(x)
    critical=1/f(mp.mpf(10)/9)
    assert mp.mpf('173.89503541390')<critical<mp.mpf('173.89503541392')
    # A concrete C=200 choice in the refined bound.
    x2=mp.mpf(21)/19
    assert 1<x2<mp.mpf(10)/9 and 200*f(x2)>1
    numerical=[]
    for m in (1,3,7,100,10000):
        n=16*m; N=36*m*m
        for k in sorted({1,2*m-1,2*m}):
            for xr in (Q(19,18),Q(21,19)):
                x=float(xr); p=x*k/(10*m); z=.9*x; T=4*m*k
                degree_log=float(binom.logcdf(k-1,10*m,p))
                degree_bound=-k*(x-1-math.log(x))
                capacity_log=float(binom.logsf(T-1,N,p))
                capacity_bound=-T*(math.log(1/z)-1+z)
                assert degree_log<=degree_bound+1e-8
                assert capacity_log<=capacity_bound+1e-8
                numerical.append({'m':m,'k':k,'x':str(xr),
                                  'degree_log_probability':None if not math.isfinite(degree_log) else degree_log,
                                  'degree_log_bound':degree_bound,
                                  'capacity_log_probability':None if not math.isfinite(capacity_log) else capacity_log,
                                  'capacity_log_bound':capacity_bound})
    generic=[]
    for dd in (Q(3,5),Q(2,3),Q(3,4),Q(9,10),Q(99,100)):
        aa=(1-dd)/2; bb=(1+dd)/2; ss=(3*dd-1)/2
        nn=4*dd.denominator
        assert (aa*nn).denominator==(bb*nn).denominator==(ss*nn).denominator==1
        assert int(ss*nn)%2==0
        assert 0<ss<bb and bb>dd and aa+ss==dd
        rho=bb*ss/dd**2
        assert 0<rho<1
        generic.append({'d':str(dd),'n_multiple':nn,'rho':str(rho)})
    return {'critical_constant':str(critical),'C200_lambda':'21/19',
            'C200_rate_product':str(200*f(x2)),
            'exact_tail_checks':numerical,'generic_family_checks':generic}


def main():
    counts=[]
    for m in range(1,17):
        adj=adjacency(m); n=16*m
        da=[len(s) for s in adj]
        assert da[:4*m]==[12*m]*(4*m) and da[4*m:]==[10*m]*(12*m)
        eb=sum(len(adj[v]&set(range(4*m,n))) for v in range(4*m,n))//2
        assert eb==36*m*m
        counts.append({'m':m,'internal_edges':eb,'total_edges':sum(da)//2})
    report={'independent_host_counts':counts,'rates':rates(),
            'exact_small_hamilton_packing':small_packing(),
            'full_host_packing_witnesses':[witness(1,1),witness(1,2),witness(2,3),witness(2,4)]}
    Path('audit_checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'all assertions passed','host_sizes_checked':len(counts),
                      'critical_constant':report['rates']['critical_constant'],
                      'small_packing':{k:v for k,v in report['exact_small_hamilton_packing'].items()
                                       if k not in ('ordered_edges','4packing_witness_cycle_masks')},
                      'witness_cases':[(r['m'],r['k']) for r in report['full_host_packing_witnesses']]},indent=2))

if __name__=='__main__': main()
