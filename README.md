# A capacity obstruction to growing Hamilton packings in dense irregular graphs

Zenodo: [doi:10.5281/zenodo.24715567](https://doi.org/10.5281/zenodo.24715567) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
We prove that the universal growing-degree hitting-time equivalence between minimum degree $k$ and packing $\lfloor k/2 \rfloor$ edge-disjoint Hamilton cycles (plus a disjoint perfect matching when $k$ is odd) fails on irregular super-Dirac host graphs. For every $m \ge 1$, the explicit $16m$-vertex host $H^{(m)}$ of minimum degree $5n/8$ admits the full packing for all $1 \le k \le n/8$, yet satisfies
$$\mathbb{P}(\tau_k = \sigma_k) \le n e^{-k/684} + e^{-kn/3120}$$
in the uniform random-order edge process. Failure occurs with high probability whenever $k / \log n \to \infty$ (and already for $k \ge C \log n$ with $C > (1/9 - \log(10/9))^{-1}$), and the same capacity obstruction extends to every fixed super-Dirac margin $0 < \varepsilon < 1/2$.

## Repository Contents
- `main.tex` / [`main.pdf`](main.pdf) — Complete manuscript with full proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_irregular_dirac_host.pdf`, `fig2_capacity_deficit_vs_k.pdf`, `fig3_epsilon_margin_and_audit.pdf`).
- `explore.py` — Exhaustive small-graph cut-capacity checks, host validation, and exact rational constant checks.
- `audit.py` — Independent host construction, constructive cycle/matching witnesses, and $K_{2,3,3}$ enumeration.
- `independent_audit.py` — Independent constructive packing witnesses across all 156 $(m, k)$ pairs ($m \le 12$), tail checks, exact rational MGF inequalities, and random-order empirical trials.

## Reproducibility
```bash
python explore.py
python audit.py
python independent_audit.py --trials 6 --output independent_audit.json
pdflatex main.tex && pdflatex main.tex
```
