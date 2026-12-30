# Proof Notes for PC-1720: Transport-Induced Qubit Errors in Disordered Non-Abelian Hall Devices

> **Honest Scope:** This is a **partial result** toward `PC-1720` (`PC-001720`). A complete *ab initio* predictive theory verified against direct topological-qubit $T_1/T_2$ or braid-gate fidelity measurements in a disordered non-Abelian Hall device does not yet exist: the exact microscopic $\nu = 5/2$ order (Pfaffian vs. anti-Pfaffian vs. PH-Pfaffian vs. disorder-induced puddles) remains experimentally debated, and direct non-Abelian braid-gate infidelity measurements are not yet available. This work explicitly builds on (with zero overlap) and credits [OpenRSI-Foundation/physics-commons#3159](https://github.com/OpenRSI-Foundation/physics-commons/issues/3159) (Qingyun Qian, accepted partial result).

---

## Theorem 1 — Exact Non-Abelian Ising Channel, Parity-Exchange Selection Rules, and Lindblad Spectral Structure

**Setup.** Take four computational Ising $\sigma$ anyons with Majorana operators $\gamma_1, \dots, \gamma_4$ satisfying $\{\gamma_i, \gamma_j\} = 2\delta_{ij}$:
$$\gamma_1 = X \otimes I, \quad \gamma_2 = Y \otimes I, \quad \gamma_3 = Z \otimes X, \quad \gamma_4 = Z \otimes Y.$$
The total fermion parity is $\Pi_{1234} = (-i\gamma_1\gamma_2)(-i\gamma_3\gamma_4) = Z \otimes Z$, partitioning $\mathbb{C}^4$ into the even computational qubit subspace $\{|00\rangle, |11\rangle\}$ and the odd leakage subspace $\{|01\rangle, |10\rangle\}$. In the even subspace, the logical Pauli operators are $Z_L = -i\gamma_1\gamma_2$, $X_L = -i\gamma_2\gamma_3$, and $Y_L = i\gamma_1\gamma_3$.

1. **Category Consistency & Majorana Equivalence.** Using the Ising fusion ring $\{I, \sigma, \psi\}$ with $F^{\sigma\sigma\sigma}_\sigma = \frac{1}{\sqrt{2}}\begin{pmatrix}1 & 1\\ 1 & -1\end{pmatrix}$, $R^{\sigma\sigma}_I = e^{-i\pi/8}$, $R^{\sigma\sigma}_\psi = e^{3i\pi/8}$, $R^{\psi\psi}_I = -1$, and $R^{\sigma\psi}_\sigma = R^{\psi\sigma}_\sigma = -i$, `scripts/prove_theorem_1.py` symbolically verifies all admissible pentagon and both-sign hexagon identities, the Yang–Baxter relations $B_1 B_2 B_1 = B_2 B_1 B_2$ and $B_2 B_3 B_2 = B_3 B_2 B_3$ with $B_1 = B_3 = R$ and $B_2 = F R F$, and exact equality (up to global phase $e^{-i\pi/8}$) with the Majorana braids $B_k = \exp(-\frac{\pi}{4}\gamma_k\gamma_{k+1})$.

2. **Pair-Creation–Wind–Re-Fusion Selection Rules.** Introduce a thermally created pair $(\sigma_5, \sigma_6)$ in the vacuum channel $P_{56}^I = \frac{1}{2}(I - i\gamma_5\gamma_6)$. A full monodromy of $\sigma_5$ encircling a subset $S \subseteq \{1,2,3,4\}$ yields
   $$W_S = \prod_{k \in S} (-\gamma_5 \gamma_k).$$
   - **Even $|S|$:** $\gamma_5$ cancels pairwise; $W_S$ commutes with $i\gamma_5\gamma_6$ and with $\Pi_{1234}$, so vacuum re-fusion occurs with exact probability $p_I = 1$ ($p_\psi = 0$). Specifically, $S=\{1,2\} \mapsto Z_L$, $S=\{2,3\} \mapsto X_L$, $S=\{1,3\} \mapsto Y_L$, and $S=\{1,2,3,4\} \mapsto -\Pi_{1234}$ (trivial global phase inside fixed parity).
   - **Odd $|S|$:** one factor of $\gamma_5$ survives, so $W_S$ anticommutes with both $i\gamma_5\gamma_6$ and $\Pi_{1234}$. Vacuum re-fusion is **identically forbidden** ($P_{56}^I W_S P_{56}^I = 0$, $p_\psi = 1$); the pair must pay the neutral fermion gap $\Delta_\psi$ to re-fuse as $\psi$ and deterministically flips total computational parity into the odd leakage sector.
   - **Single-anyon swap ($B_{52}$):** exchanging $\sigma_5$ with a computational anyon yields exact $p_I = p_\psi = 1/2$.

3. **3-Axis Pauli + Coherent Splitting Lindblad Generator & Exceptional Point.** With independent loop rates $(\Gamma_X, \Gamma_Y, \Gamma_Z)$ and coherent splitting $H = \frac{\hbar\omega}{2} Z_L$, the Bloch generator is
   $$\mathcal{L}_{\mathrm{Bloch}} = \begin{pmatrix} -2(\Gamma_Y+\Gamma_Z) & -\omega & 0 \\ \omega & -2(\Gamma_X+\Gamma_Z) & 0 \\ 0 & 0 & -2(\Gamma_X+\Gamma_Y) \end{pmatrix}.$$
   Its exact eigenvalues are $\lambda_Z = -2(\Gamma_X + \Gamma_Y)$ and
   $$\lambda_\pm = -(\Gamma_X + \Gamma_Y + 2\Gamma_Z) \pm \sqrt{(\Gamma_X - \Gamma_Y)^2 - \omega^2}.$$
   At $\omega_{\mathrm{EP}} = |\Gamma_X - \Gamma_Y|$, the $(X,Y)$ subspace exhibits a non-Hermitian **exceptional point** (algebraic multiplicity $2$, geometric multiplicity $1$) separating overdamped and underdamped coherence decay. For $\omega = 0$, the exact Choi-basis trace norm proves $\|\mathcal{E} - \mathcal{I}\|_\diamond = 2(1 - p_I) = 2(1 - F_e) = 3(1 - F_{\mathrm{avg}})$. For single-anyon poisoning rate $\Gamma_{\mathrm{poison}} = \sum_{j=1}^4 \gamma_j$, parity decays as $\langle \Pi_{1234}(t)\rangle = e^{-2\Gamma_{\mathrm{poison}} t}$, giving $T_P = 1/(2\Gamma_{\mathrm{poison}})$.

4. **Non-Commuting Braid Interruption.** Because $B_2$ conjugates $Z_L \to -Y_L$ and $Y_L \to Z_L$, interrupting a noisy interval of duration $\tau$ with $B_2$ yields $B_2^\top e^{\mathcal{L}\tau/2} B_2 e^{\mathcal{L}\tau/2} \neq e^{\mathcal{L}\tau}$, producing a measurable non-commuting BCH discrepancy relative to unrotated or twirled approximations (`data/results_t1.json`).

---

## Theorem 2 — Exact Bulk–Edge Majorana Coupling, Phase-Shift Audit, and Readout-Error Bound

From Rosenow, Halperin, Simon, and Stern (`arXiv:0906.0310v1`, PRB 80, 155305, 2009), a localized bulk Majorana mode coupled with strength $\lambda$ to a neutral edge mode of velocity $v_n$ modifies the Fabry–Pérot interference current (in the short-interferometer limit $b \ll \hbar v_n / |e^* V|$) by
$$J_{\mathrm{imp}}(x) = \left(1 + \frac{i}{2x}\right)^{-1/2}, \qquad x = \frac{\hbar \lambda^2}{v_n |e^* V|}.$$

1. **Exact Modulus, Phase, Monotonicity, and Series Expansions.** For all $x > 0$:
   $$|J_{\mathrm{imp}}(x)| = \left(\frac{4x^2}{4x^2 + 1}\right)^{1/4}, \qquad \arg J_{\mathrm{imp}}(x) = -\frac{1}{2}\arctan\!\left(\frac{1}{2x}\right),$$
   with strictly positive derivatives $\frac{d}{dx}\arg J_{\mathrm{imp}}(x) = \frac{1}{4x^2+1} > 0$ and $\frac{d}{dx}|J_{\mathrm{imp}}(x)| = \frac{1}{\sqrt{2x}(4x^2+1)^{5/4}} > 0$. The small-$x$ expansion matches Eq. (23), $(1-i)\sqrt{x} + (1+i)x^{3/2} - \frac{3}{2}(1-i)x^{5/2} + \mathcal{O}(x^{7/2})$, and the large-$x$ expansion matches Eq. (24), $1 - \frac{i}{4x} - \frac{3}{32x^2} + \frac{5i}{128x^3} + \mathcal{O}(x^{-4})$. The exact causal Laplace integral $\frac{2}{\sqrt{\pi}}\int_0^\infty e^{-y^2} e^{-iy^2/(2x)}\,dy = (1 + i/(2x))^{-1/2}$ agrees to $< 10^{-40}$ in `mpmath` and $< 10^{-13}$ in composite 64-point Gauss–Legendre C++17 quadrature.
2. **Phase-Shift Verification (`arXiv:0906.0310v1`, `AUD-01`).** High-resolution (300 dpi) visual inspection of the typeset PDF of `arXiv:0906.0310v1` confirms that page 2 prints a universal low-to-high-voltage phase shift of $e^{i\pi/4}$, in exact agreement with page 5 Eqs. (22)–(24) and Fig. 2, which yield $\arg J_{\mathrm{imp}}(\infty) - \arg J_{\mathrm{imp}}(0^+) = 0 - (-\pi/4) = \pi/4$. (An earlier 110-dpi misreading of $e^{i\pi/4}$ as $e^{3i\pi/4}$ has been withdrawn and corrected across the proof, audit data, figure, log, and trace.)
3. **Half-Power Distance & Helstrom Readout Bound.** $|J_{\mathrm{imp}}(x)|^2 = 1/2$ occurs at $x_{1/2} = \frac{1}{2\sqrt{3}} \approx 0.2887$. For $\lambda_E(d) = \hbar\lambda^2/v_n = \Delta_n e^{-d/\xi_n}$, topological decoupling requires $d > d^*(E_{\mathrm{eff}}) = \xi_n \ln(\Delta_n / (x_{1/2} E_{\mathrm{eff}}))$. Convolving with the linear-response Fermi kernel $-\partial f/\partial \epsilon$ quantifies finite-$T$ smoothing, and the Gaussian Helstrom bound $P_{\mathrm{err}} = \frac{1}{2}\operatorname{erfc}(\mathrm{SNR}_0(1-|J_{\mathrm{imp}}(x)|)/\sqrt{2})$ quantifies degradation of odd–even parity readout as bulk Majoranas hybridize with the edge.

---

## Theorem 3 — Transport-to-Error Inversion, Identifiability No-Go, and Real Sample Predictions

For fractionally charged $e^* = e/4$ excitations hopping in a 2D disordered quantum Hall insulator with dielectric constant $\epsilon_r$ and localization length $\xi_c$ (Shklovskii 2024, `arXiv:2403.19793v8`, Eqs. (4)–(7)):
$$T_{\mathrm{ES}} = \frac{C_{\mathrm{ES}} (e^*)^2}{4\pi\epsilon_0 \epsilon_r k_B \xi_c}, \qquad C_{\mathrm{ES}} = 6.2 \text{ (2D)}, \qquad E_0 = \frac{2 k_B T_{\mathrm{ES}}}{e^* \xi_c}.$$

1. **Exact $e^* = e/4$ Scaling Laws.** Relative to electrons ($q=e$) at identical $\xi_c$, $T_{\mathrm{ES}}(e/4) / T_{\mathrm{ES}}(e) = 1/16$, $E_0(e/4) / E_0(e) = 1/4$, and the Einstein–Smoluchowski product satisfies $n_{\mathrm{qp}} D_{\mathrm{qp}} = k_B T \sigma_{xx} / (e^*)^2 = 16\,k_B T \sigma_{xx} / e^2$, with $\sigma_{xx} = \rho_{xx}/(\rho_{xx}^2 + R_{xy}^2)$ and $R_{xy}(5/2) = \frac{2}{5} h/e^2 \approx 10325.12\ \Omega$.
2. **Saddle-Point & Arrhenius–ES Crossover.** Minimizing $f(r) = 2r/\xi_c + A_c/(k_B T r)$ gives a unique global minimum $r^*(T) = \sqrt{A_c \xi_c / (2 k_B T)}$. Equating $\ln\sigma_{xx}^{\mathrm{act}}(T) = \ln\sigma_0^{\mathrm{act}} - \Delta_{5/2}^{\mathrm{meas}}/(2 k_B T)$ and $\ln\sigma_{xx}^{\mathrm{ES}}(T) = \ln\sigma_0^{\mathrm{ES}} - \sqrt{T_{\mathrm{ES}}/T}$ yields the exact quadratic in $u = T^{-1/2}$ with unique positive physical root $u_+ = (\sqrt{T_{\mathrm{ES}}} + \sqrt{T_{\mathrm{ES}} + 2\Delta_{5/2}^{\mathrm{meas}} \ln(\sigma_0^{\mathrm{act}}/\sigma_0^{\mathrm{ES}})})/\Delta_{5/2}^{\mathrm{meas}}$.
3. **Identifiability No-Go & Non-Ohmic Resolution.** Ohmic $\sigma_{xx}(T)$ measures only the product $n_{\mathrm{qp}} D_{\mathrm{qp}}$ (rank-$1$ sensitivity matrix in $(\ln n_{\mathrm{qp}}, \ln D_{\mathrm{qp}})$), so it cannot separate quasiparticle density from diffusivity alone. Combining Ohmic $T_{\mathrm{ES}}$ and non-Ohmic $I$–$V$ scale $E_0$ yields a globally invertible log-Jacobian with $\det J = -1$:
   $$\xi_c = \frac{2 k_B T_{\mathrm{ES}}}{e^* E_0}, \qquad \epsilon_r^{\mathrm{eff}} = \frac{C_{\mathrm{ES}} (e^*)^3 E_0}{8\pi\epsilon_0 (k_B T_{\mathrm{ES}})^2}.$$
4. **Illustrative Single-Hop Timescales on Published Samples (`data/results_t3.json`, `figures/fig2_sample_lifetimes.png`).** The table below reports **illustrative single-hop timescales** $\tau_{\mathrm{hop}} = 1/(2\Gamma_{\mathrm{hop}})$ using assumed $\nu_0 = \Delta_n/h$ ($\Delta_n = 0.027 E_C$) and $\xi_c \in [2.3,\,6.0]\,\ell_B$. **These are not predicted device parity lifetimes**, because they omit quasiparticle number $N_{\mathrm{qp}}$, device area $A$, and winding geometry, and vary by $\sim 5\text{–}6$ decades across $\xi_c \in [2.3,\,6.0]\,\ell_B$; no agreement with Willett et al.'s observed hours-to-days $\pi$-jump stability is claimed.

   | Sample | $B_{5/2}$ (T) | $E_C$ (K) | $\kappa$ | $\Delta_{5/2}^{\mathrm{meas}}$ (mK) | $T_{\mathrm{ES}}(e/4,\,2.3\ell_B)$ (K) | $\tau_{\mathrm{hop}}^{\mathrm{act}}(20\,\mathrm{mK})$ (s) | $\tau_{\mathrm{hop}}^{\mathrm{ES}}(20\,\mathrm{mK}),\ \xi_c\in[6.0,2.3]\ell_B$ (s) | $\tau_{\mathrm{hop}}^{\mathrm{ES}}(10\,\mathrm{mK}),\ \xi_c\in[6.0,2.3]\ell_B$ (s) |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | Samkharadze 2011 A | 1.373 | 59.16 | 2.149 | 88 | 9.97 | `1.36e-10` | `[1.51e-5, 7.45e-2]` | `[4.63e-3, 7.73e+2]` |
   | Dean 2008 | 2.647 | 82.14 | 1.548 | 262 | 13.84 | `7.57e-9` | `[1.28e-4, 2.87]` | `[1.09e-1, 1.55e+5]` |
   | Samkharadze 2011 B | 4.599 | 108.28 | 1.174 | 446 | 18.24 | `5.71e-7` | `[1.08e-3, 1.07e+2]` | `[2.50, 2.91e+7]` |
   | Kumar 2010 (inferred $\Delta$) | 4.963 | 112.48 | 1.130 | 560 | 18.95 | `9.50e-6` | `[1.49e-3, 1.85e+2]` | `[4.01, 6.36e+7]` |
   | Chung 2021 (record) | 3.309 | 91.84 | 1.384 | 820 | 15.47 | `7.74e-3` | `[2.92e-4, 1.16e+1]` | `[3.65e-1, 1.17e+6]` |
   | Willett 2023 FPI ($\Delta$ bracket) | 6.716 | 130.85 | 0.972 | 600 | 22.05 | `2.22e-5` | `[5.74e-3, 1.78e+3]` | `[2.86e+1, 1.67e+9]` |

   The Einstein–Smoluchowski $1\,\mathrm{Hz}$ scale at $20\,\mathrm{mK}$ corresponds to $R_{xx}^{1\,\mathrm{Hz}} = 0.619\,\mu\Omega$, far below standard bulk $R_{xx}$ noise floors. Distinct non-$\nu=5/2$ benchmarks (`Werkmeister2025` Abelian graphene $\nu=4/3$ RTN; `Kim2026` bilayer graphene even-denominator FPI; `Banerjee2018`/`Dutta2022` thermal Hall) are separated and explicitly labeled.

---

## Theorem 4 — Disordered Majorana Splitting, Optimal Braid Time, and Puddle Scaling

1. **Intervortex Splitting Integral (`arXiv:0905.0035`, Eq. (6) $\to$ (7)).** Under $u = \sqrt{a^2+y^2}-a = s^2$, the line integral converges smoothly and matches the stationary-phase prefactor $-2/(\pi^{3/2}\sqrt{p_F R})$ and $\pi/4$ oscillation phase shift (`data/results_t4.json`).
2. **Random-Phase & Extreme-Value Processor Tail.** For uniform phase $\phi \in [0, 2\pi)$, $|E|/A = |\cos\phi|$ has exact mean $2/\pi$, RMS and median $1/\sqrt{2}$, and 99th percentile $\sin(0.99\pi/2)$. For multi-path Rayleigh superposition over $N_q$ independent qubits, the worst-case median scales as $\sigma\sqrt{2\ln(N_q/\ln 2)}$, quantified up to $N_q = 10^6$ and cross-checked with 200,000-event C++17 Monte Carlo.
3. **Optimal Braid Duration & Quasihole Separation.** Minimizing diabatic plus transport error yields:
   - $C^1$ ramp: $\tau_b^* = \left(\frac{2\hbar^2}{\Delta_n^2 \Gamma}\right)^{1/3}$, $\epsilon_{\min} = \frac{3}{2^{2/3}}\left(\frac{\hbar\Gamma}{\Delta_n}\right)^{2/3}$.
   - Exponential Landau–Zener: $\tau_b^* = \frac{\hbar}{c_{\mathrm{LZ}}\Delta_n}\ln\!\left(\frac{c_{\mathrm{LZ}}\Delta_n}{\hbar\Gamma}\right)$, $\epsilon_{\min} = \eta(1 + \ln\eta^{-1})$ with $\eta = \hbar\Gamma/(c_{\mathrm{LZ}}\Delta_n)$.
   - Fixed-$\tau_b$ optimal separation: $R^* = \frac{\xi_n}{2}\ln\!\left(\frac{2\ell_B A^2}{\xi_n \Gamma \tau_b}\right)$, balancing exponential splitting decay against linear perimeter transport risk.
4. **Domain-Wall Puddle Hybridization.** In Pf/aPf puddle networks (`arXiv:1711.06278`, `1711.11557`, `1801.10149`), internal neutral Majorana modes avoid thermal-metal percolation only when mean puddle spacing satisfies $l_{\mathrm{dw}} \gg \xi_n$, tabulated quantitatively in `data/results_t4.json`.

---

## Theorem 5 — Full 96-Dimensional Non-Abelian VRH Master Equation with Exact Flat Branch-Cut Connection

`scripts/prove_theorem_5.py` places four computational Ising anyons at explicit 2D coordinates $\sigma_1=(35,0)$, $\sigma_2=(66,0)$, $\sigma_3=(95,0)$, $\sigma_4=(125,0)\,\mathrm{nm}$ (downward vertical branch cuts $x=x_k,\,y<0$) and six localized hopping sites $\mathbf{r}_0=(0,0)$, $\mathbf{r}_1=(48,-28)$, $\mathbf{r}_2=(78,-28)$, $\mathbf{r}_3=(82,28)$, $\mathbf{r}_4=(110,-28)$, $\mathbf{r}_5=(48,28)\,\mathrm{nm}$. Each straight directed segment $i\to j$ applies the ordered product of crossing operators $C_k^{s} = (\gamma_5\gamma_k)^{s}$ ($s=+1$ for $+x$ crossing, $s=-1$ for $-x$ crossing, $C_k^\dagger = -C_k = C_k^{-1}$) restricted to the exact 4D total-parity-conserving 6-anyon subspace $\Pi_{1234}\Pi_{56}=+1$. Thus $U_{j\to i} \equiv U_{i\to j}^\dagger$ holds identically on all 30 directed edges (max error `0.000e+00`). In the canonical spanning-tree gauge $G_s = U_{0\to s}$ (parallel transport back to reservoir site `0`), all tree edges equal $I_4$ while nontrivial closed loops preserve their exact gauge-invariant holonomies (`0-1-2-3-0` $\mapsto +i Z_L$, `0-5-2-4-3-0` $\mapsto +i X_L$, `0-1-5-0` $\mapsto C_1$, `0-5-2-3-0` $\mapsto C_2$, `0-1-2-5-0` $\mapsto C_1$, `0-5-0` $\mapsto I_4$).

Propagating the 96-dimensional Lindblad master equation ($W = 25\,\mathrm{mK}$, $T = 22\,\mathrm{mK}$, $\Delta_c = 240\,\mathrm{mK}$, $\tau = 2\,\mu\mathrm{s}$, $M = 40$, random-phase neutral Majorana $H$, mid-interval braid $B_2$, averaging strictly after propagation) yields mean infidelity **`1.304432e-01`** (`13.04%`, std `9.19%`, max `42.44%`), odd-parity leakage **`8.419110e-02`** (`8.42%`), and in-flight probability `1.724e-04`. **All seven controls pass** (`data/results_t5.json`, `figures/fig4_master_eq_controls.png`): (0) **retracing controls** for every single edge `(0,j)<->(j,0)` (`j=1..5`, including `(0,5)`) and the full 5-edge star tree give exact zero leakage (`0.000e+00`, both gauge-fixed and unfixed site-`0` return) and infidelity `<= 7.11e-14`; (1) zero disorder ($W=0$): `9.757e-02` (`1.34x` disorder amplification); (2) Abelian Laughlin $\nu=1/3$ (inverse phases $e^{\pm i2\pi/3}$): max infidelity `1.105e-12`, leakage `0.000e+00`; (3) commuting $Z_L$-only 4-cycle (`0-1-2-3-0`): `3.064e-02`, leakage `0.000e+00` (`4.26x` non-commuting excess); (4) Jensen gap (average after minus average before): `-2.827e-02` (`-2.83` pp); (5) static Schur resonance breakdown; and (6) time-step invariance (`n_steps=2,4,8,16`). Independent C++17 RK4 (`64,609` steps) agrees to `8.837e-14` (`leak_diff = 9.562e-15`, `rev_unitarity_err = 0`).
