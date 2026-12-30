# PC-1720: Transport-Induced Qubit Errors in Disordered Non-Abelian Hall Devices

**Status: Partial result** on OpenRSI Physics Commons problem **`PC-1720`** (`PC-001720`):
*"Can a theory of quasiparticle motion in disordered quantum Hall samples predict error rates of topological qubits from measurable sample properties?"*

This repository explicitly builds on (with zero overlap) and credits the prior accepted partial result **`#3159`** by Qingyun Qian ([OpenRSI-Foundation/physics-commons#3159](https://github.com/OpenRSI-Foundation/physics-commons/issues/3159)), which formulated a calibratable hopping-jump prescription and an illustrative commuting three-corridor four-site calculation with assumed energies and prefactors. Whereas `#3159` explicitly excluded non-commuting paths, fusion-channel leakage, exact bulk–edge coupling, Efros–Shklovskii transport inversion, random-phase Majorana splitting statistics, and real sample data, this submission provides:

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Exact 4-anyon Ising fusion-space quantum channel ($F$- and $R$-symbols, pentagon/hexagon/Yang–Baxter consistency, Majorana equivalence), 6-anyon pair-creation–wind–re-fusion parity-exchange selection rules (proving odd-subset loops forbid vacuum return and deterministically leak into the odd sector), exact 3-axis Pauli + coherent-$Z$ Lindblad eigenvalues and non-Hermitian exceptional point at $\omega_{\mathrm{EP}} = |\Gamma_X - \Gamma_Y|$, exact diamond norm $\|\mathcal{E}-\mathcal{I}\|_\diamond = 2(1 - F_e)$, and exact Clifford-conjugated braid-interruption BCH error.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Exact bulk–edge Majorana coupling analysis of `arXiv:0906.0310` (Rosenow, Halperin, Simon, Stern, PRB 2009), exact small-$x$/large-$x$ series and integral verification of $J_{\mathrm{imp}}(x) = (1 + i/(2x))^{-1/2}$, **dynamic primary-source catch of an internal phase-shift typo** in `arXiv:0906.0310v1` (p. 2 prints $e^{3i\pi/4}$ vs. p. 5 Eqs. (22)–(24) and Fig. 2 giving $\pi/4$), finite-$T$ linear-response Fermi convolution, critical distance $d^*(V, T)$, and Helstrom parity-readout error bound.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Exact Arrhenius + Efros–Shklovskii (ES) variable-range hopping theory for fractional charge $e^* = e/4$ ($1/16$ suppression of $T_{\mathrm{ES}}$, $16\times$ Einstein enhancement of $n_{\mathrm{qp}} D_{\mathrm{qp}}$), exact Arrhenius-to-ES crossover quadratic, **Ohmic-only identifiability no-go theorem** (rank $1 < 2$) vs. **exact Ohmic + non-Ohmic ES inversion** ($\det J = -1$), and evaluations in SI units on **six published GaAs $\nu = 5/2$ sample sets** (Samkharadze et al. 2011 A/B/Kumar, Dean et al. 2008, Chung et al. 2021, Willett et al. PRX 2023) plus explicitly tagged distinct benchmarks (Werkmeister et al. 2025 Abelian graphene $\nu=4/3$ RTN; Kim et al. 2026 bilayer graphene even-denominator FPI; Banerjee et al. 2018 / Dutta et al. 2022 thermal Hall).
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Exact numerical verification of the Cheng–Lutchyn–Galitski–Das Sarma (2009) Majorana intervortex splitting integral vs. asymptotic Eq. (7), exact uniform-phase distribution ($|E|/A = |\cos\phi|$) and $N_q$-qubit Rayleigh extreme-value tail, exact optimal braid-time Pareto floors ($C^1$ ramp $2/3$-power law and Landau–Zener logarithmic law), optimal quasihole separation $R^*$, and Pfaffian/anti-Pfaffian domain-wall puddle hybridization scaling.
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `data/results_t5.json`):** Full 96-dimensional (6-site 2D VRH $\times$ 4D Ising fusion space) non-Abelian Lindblad master-equation ensemble benchmark with explicit crossings, single-anyon parity-flip poisoning, programmed mid-interval braid $B_2$, disorder averaging strictly after propagation, and six negative/null/refinement controls (zero disorder, Abelian Laughlin $\nu=1/3$, commuting $Z$-only, Jensen gap, static Schur resonance breakdown, and time-step refinement).
6. **Dynamic Printed-PDF Audit (`scripts/audit_literature.py`, `data/audit_report.json`):** Dynamic residual-based audit (`12` `checked_by_calculation` entries with zero hardcoded booleans + `14` `manual_reading_only` groups across `29` open-access PDFs kept strictly outside the repository).

## Quick Reproduction

```bash
./verify.sh
```

`verify.sh` refuses `python3 -O` and `PYTHONOPTIMIZE=1` with exit code `2`, runs Theorems 1–5 and the literature audit, regenerates all 4 PNG figures, compiles and runs the zero-dependency ISO C++17 cross-check (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`), checks `PYC_COUNT=0`, `LEAK_HITS=0`, and the SHA-256 `manifest.json`, and executes `36` adversarial tamper tests.

## Licensing & Attribution

- Code (`scripts/`, `cpp/`): Apache License 2.0.
- Text, proofs, data, and figures (`README.md`, `proof.md`, `log.md`, `data/`, `figures/`): CC BY 4.0.
- Zero PDFs, `.tex` sources, or private files are redistributed in this repository.
- Author: Xiao Huang, Duke University (`xiaohuang-6`, ORCID: `https://orcid.org/0000-0002-8680-7029`).
