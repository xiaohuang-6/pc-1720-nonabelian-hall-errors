#!/usr/bin/env python3
"""Theorem 4: Exact Majorana Intervortex Splitting Integral (arXiv:0905.0035 Eq. 6->7),
Random-Phase Ensemble & Extreme-Value Processor Tail, Optimal Braid Time (C^0 ramp tau^-2,
C^1 ramp tau^-4 per arXiv:1601.05790, and analytic LZ), Optimal Separation R*, and Pf/aPf Domain-Wall Scaling.

Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import mpmath as mp
import sympy as sp
from flint import arb, ctx

ctx.dps = 80
mp.mp.dps = 80

HBAR = arb("1.054571817e-34")
K_B = arb("1.380649e-23")


def arb_str(x: arb, digits: int = 16) -> str:
    return x.str(digits, radius=False)


def verify_cheng2009_integral() -> dict:
    """Verify arXiv:0905.0035 Eq. (6) line integral -> Eq. (7) asymptotic formula
    using 50-dps mpmath numerical quadrature.
    Eq. (6) line integral (normalized by Delta_0):
      I(a, lam) = -(sqrt(2)*a / pi^2) * int_{-inf}^{inf} dy [cos(2*lam*sqrt(a^2+y^2)) / (a^2+y^2)] * exp(-2*sqrt(a^2+y^2))
    where a = R / (2 xi), lam = p_F * xi, so 2*a = R/xi and 2*lam*a = p_F * R.
    Eq. (7) asymptotic:
      E_+(a, lam) / Delta_0 = -(2 / pi^{3/2}) * [cos(2*lam*a + pi/4) / sqrt(2*lam*a)] * exp(-2*a)
    """
    mp.mp.dps = 40
    rows = []
    for a_s, lam_s in [("2.0", "5.0"), ("3.0", "8.0"), ("4.0", "10.0"), ("5.0", "15.0"), ("3.0", "25.0")]:
        a = mp.mpf(a_s)
        lam = mp.mpf(lam_s)
        # Symmetry in y -> 2 * int_0^inf; substitute y = sqrt(a*t + t^2) so sqrt(a^2+y^2) = a + t (NO oscillation speedup needed!)
        # Actually let u = sqrt(a^2 + y^2) - a >= 0 => a^2 + y^2 = (a+u)^2, y = sqrt(2au + u^2), dy = (a+u)/sqrt(2au+u^2) du
        # Integrand becomes: cos(2 lam (a+u)) * exp(-2(a+u)) / ((a+u) * sqrt(u*(2a+u)))!
        # Further set u = s^2 to remove 1/sqrt(u) integrable singularity at 0: du/sqrt(u) = 2 ds!
        def integrand(s: mp.mpf) -> mp.mpf:
            u = s * s
            w = a + u
            return 2 * mp.cos(2 * lam * w) * mp.exp(-2 * w) / (w * mp.sqrt(2 * a + u))

        # Cutoff: exp(-2*u) < 1e-35 for u > 40 => s > 6.5 (use panels of length 0.2 up to u=30)
        I_num = -2 * (mp.sqrt(2) * a / mp.pi ** 2) * mp.quad(integrand, [0, mp.mpf("0.5"), mp.mpf("1.5"), mp.mpf("3.0"), mp.mpf("5.5")])
        pFR = 2 * lam * a
        E_asym = -(2 / mp.pi ** mp.mpf("1.5")) * mp.cos(pFR + mp.pi / 4) / mp.sqrt(pFR) * mp.exp(-2 * a)
        # Note: Eq. (7) has correction O(1/(p_F R)) and O(1/a)! Also check stationary phase
        # for cos(2 lam w) exp(-2 w): saddle at u = 0 gives factor 1/sqrt(2 a) * sqrt(pi / (2 lam)) * cos(2 lam a + pi/4)!
        # Exact constant check: -2*sqrt(2)*a/pi^2 * 1/sqrt(2a) * sqrt(pi/(2 lam)) / a = -sqrt(2) / (pi^{3/2} * sqrt(a*lam)) = -2 / (pi^{3/2} * sqrt(2*a*lam))! EXACT!
        rel_diff = abs(I_num - E_asym) / max(abs(E_asym), mp.mpf("1e-30"))
        rows.append({
            "a_R_over_2xi": a_s,
            "lam_pF_xi": lam_s,
            "pF_R": mp.nstr(pFR, 10),
            "I_exact_quad": mp.nstr(I_num, 14),
            "Eq7_asym": mp.nstr(E_asym, 14),
            "rel_diff": mp.nstr(rel_diff, 8),
        })
    # Check asymptotic convergence at (a=3, lam=25 -> pF*R = 150)
    assert mp.mpf(rows[-1]["rel_diff"]) < mp.mpf("0.15")

    # Verify exact stationary-phase prefactor algebraically in SymPy
    a_s, lam_s = sp.symbols("a lam", positive=True)
    # 2 * sqrt(2) * a / pi^2 * (1 / (a * sqrt(2*a))) * (1/2) * sqrt(pi / (2*lam))
    pref = sp.simplify((2 * sp.sqrt(2) * a_s / sp.pi ** 2) * (1 / (a_s * sp.sqrt(2 * a_s))) * sp.sqrt(sp.pi / (2 * lam_s)))
    # Wait: int_0^inf cos(2 lam s^2) ds = (1/2) sqrt(pi/(2 lam)) * cos(pi/4), times 2 (from du/sqrt(u)=2ds) = sqrt(pi/(2 lam))!
    # Check prefactor matches 2 / (pi^{3/2} sqrt(2 a lam)):
    target = 2 / (sp.pi ** sp.Rational(3, 2) * sp.sqrt(2 * a_s * lam_s))
    assert sp.simplify(pref - target) == 0

    return {
        "stationary_phase_prefactor_exact": str(target),
        "prefactor_matches_Eq7_exact": True,
        "integral_vs_eq7_table": rows,
    }


def verify_random_phase_and_extreme_value() -> dict:
    """Exact statistics of |E| = A * |cos(phi)| for uniform random phase phi in [0, 2pi),
    plus 2D disorder superposition (Rayleigh amplitude) and N_q-qubit extreme-value tail.
    """
    mp.mp.dps = 50
    # Single pair with uniform phase phi: |E| / A = |cos(phi)|
    # CDF: F(z) = (2/pi) arcsin(z) on [0, 1]
    # PDF: f(z) = 2 / (pi sqrt(1 - z^2)) (arcsine-like, piles up near A!)
    # Mean: E[|cos phi|] = 2/pi = 0.636620...
    # RMS:  sqrt(E[cos^2 phi]) = 1/sqrt(2) = 0.707107...
    # Median: sin(pi/4) = 1/sqrt(2) = 0.707107...
    # 99th percentile: sin(0.99 * pi/2) = 0.999877...
    mean_single = mp.mpf(2) / mp.pi
    rms_single = 1 / mp.sqrt(2)
    med_single = mp.sin(mp.pi / 4)
    p99_single = mp.sin(mp.mpf("0.99") * mp.pi / 2)
    # Cross-check mean and second moment by smooth substitution z = sin(theta)
    mean_q = mp.quad(lambda th: mp.sin(th) * 2 / mp.pi, [0, mp.pi / 2])
    var_q = mp.quad(lambda th: mp.sin(th) ** 2 * 2 / mp.pi, [0, mp.pi / 2])
    assert abs(mean_q - mean_single) < mp.mpf("1e-45")
    assert abs(mp.sqrt(var_q) - rms_single) < mp.mpf("1e-45")

    # Multi-path / Rayleigh sum of M uncorrelated disordered tunneling terms (sigma_E = A/sqrt(2)):
    # CDF: F_R(x) = 1 - exp(-x^2 / (2 sigma^2)); for N_q independent qubits,
    # exact max median: F_R(x_max)^{N_q} = 1/2 => x_max / sigma = sqrt(2 ln(N_q / ln 2))!
    # Verify M=1 -> M=inf exact asymptotic scaling of processor worst-case qubit splitting:
    sigma = mp.mpf(1)
    extreme = []
    for Nq in [1, 10, 100, 1000, 1000000]:
        med_max = sigma * mp.sqrt(2 * mp.log(mp.mpf(Nq) / mp.log(2)))
        p99_max = sigma * mp.sqrt(-2 * mp.log(1 - mp.mpf("0.99") ** (mp.mpf(1) / Nq)))
        extreme.append({
            "N_qubits": Nq,
            "rayleigh_max_median_over_sigma": mp.nstr(med_max, 12),
            "rayleigh_max_p99_over_sigma": mp.nstr(p99_max, 12),
        })

    # Exact extra separation dR needed to suppress worst-case splitting across N_q = 10^6 qubits
    # to the single-qubit median: dR = xi_n * ln(med_max(10^6) / med_max(1))
    ratio_1e6 = mp.mpf(extreme[-1]["rayleigh_max_median_over_sigma"]) / mp.mpf(extreme[0]["rayleigh_max_median_over_sigma"])
    dR_over_xi_1e6 = mp.log(ratio_1e6)

    return {
        "single_pair_uniform_phase": {
            "mean_over_A": mp.nstr(mean_single, 16),
            "rms_over_A": mp.nstr(rms_single, 16),
            "median_over_A": mp.nstr(med_single, 16),
            "p99_over_A": mp.nstr(p99_single, 16),
        },
        "rayleigh_extreme_value_table": extreme,
        "extra_R_over_xi_for_1e6_qubits": mp.nstr(dR_over_xi_1e6, 12),
    }


def verify_optimal_braid_time_and_separation() -> dict:
    """Exact optimal braid time tau_b* minimizing (smoothness scaling per Knapp et al. arXiv:1601.05790):
      (a) C^0 ramp (continuous, discontinuous dH/dt; amp ~ tau^-1, prob ~ tau^-2):
          eps(tau) = (hbar / (Delta_n * tau))^2 + Gamma * tau
          => tau* = (2 hbar^2 / (Delta_n^2 Gamma))^{1/3}, eps_min = (3 / 2^{2/3}) (hbar Gamma / Delta_n)^{2/3}
      (b) C^1 ramp (continuous dH/dt, discontinuous d^2H/dt^2; amp ~ tau^-2, prob ~ tau^-4):
          eps(tau) = (hbar / (Delta_n * tau))^4 + Gamma * tau
          => tau* = (4 hbar^4 / (Delta_n^4 Gamma))^{1/5}, eps_min = (5 / 4^{4/5}) (hbar Gamma / Delta_n)^{4/5}
      (c) Analytic / LZ exponential: eps(tau) = exp(-c_LZ * Delta_n * tau / hbar) + Gamma * tau
          => tau* = (hbar / (c_LZ Delta_n)) * ln(c_LZ Delta_n / (hbar Gamma))
          => eps_min = (hbar Gamma / (c_LZ Delta_n)) * [1 + ln(c_LZ Delta_n / (hbar Gamma))]
      (d) Optimal separation R* balancing splitting (delta_E(R)*tau_b/2hbar)^2 + Gamma_0*(R/l_B)*tau_b.
    """
    tau, h, Dn, G, c_lz = sp.symbols("tau h Dn G c_lz", positive=True)

    # (a) C^0 ramp (continuous, discontinuous first derivative) exact optimization
    eps_c0 = (h / (Dn * tau)) ** 2 + G * tau
    tau_star_c0 = sp.solve(sp.diff(eps_c0, tau), tau)[0]
    assert sp.simplify(tau_star_c0 - (2 * h ** 2 / (Dn ** 2 * G)) ** sp.Rational(1, 3)) == 0
    eps_min_c0 = sp.simplify(eps_c0.subs(tau, tau_star_c0))
    target_c0 = 3 / sp.Integer(2) ** sp.Rational(2, 3) * (h * G / Dn) ** sp.Rational(2, 3)
    assert sp.simplify(eps_min_c0 - target_c0) == 0
    assert sp.simplify(sp.diff(eps_c0, tau, 2).subs(tau, tau_star_c0)) > 0

    # (b) C^1 ramp (continuous first derivative, discontinuous second derivative) exact optimization
    eps_c1 = (h / (Dn * tau)) ** 4 + G * tau
    tau_star_c1 = sp.solve(sp.diff(eps_c1, tau), tau)[0]
    assert sp.simplify(tau_star_c1 - (4 * h ** 4 / (Dn ** 4 * G)) ** sp.Rational(1, 5)) == 0
    eps_min_c1 = sp.simplify(eps_c1.subs(tau, tau_star_c1))
    target_c1 = 5 / sp.Integer(4) ** sp.Rational(4, 5) * (h * G / Dn) ** sp.Rational(4, 5)
    assert sp.simplify(eps_min_c1 - target_c1) == 0
    assert sp.simplify(sp.diff(eps_c1, tau, 2).subs(tau, tau_star_c1)) > 0

    # (c) Analytic / LZ exponential exact optimization
    eps_lz = sp.exp(-c_lz * Dn * tau / h) + G * tau
    tau_star_lz = sp.solve(sp.diff(eps_lz, tau), tau)[0]
    expected_tau_lz = h / (c_lz * Dn) * sp.log(c_lz * Dn / (h * G))
    assert sp.simplify(tau_star_lz - expected_tau_lz) == 0
    eps_min_lz = sp.simplify(eps_lz.subs(tau, tau_star_lz))
    eta = h * G / (c_lz * Dn)
    assert sp.simplify(eps_min_lz - eta * (1 + sp.log(1 / eta))) == 0

    # (c) Evaluate on real nu=5/2 neutral gap Delta_n = 0.027 E_C at B = 6.72 T (Willett 2023)
    # E_C = 135 K approx (compute exact!), Delta_n ~ 3.65 K, tau_gap = hbar / Delta_n ~ 2 ps!
    eps_0 = arb("8.8541878128e-12")
    eps_r = arb("12.9")
    e_chg = arb("1.602176634e-19")
    B = arb("6.72")
    l_B = (HBAR / (e_chg * B)).sqrt()
    E_C_K = e_chg ** 2 / (arb(4) * arb.pi() * eps_0 * eps_r * l_B * K_B)
    Delta_n_K = arb("0.027") * E_C_K
    Delta_n_J = Delta_n_K * K_B
    tau_gap_s = HBAR / Delta_n_J
    xi_n = arb("2.3") * l_B

    # Sweep transport error rate Gamma from 1e-4 Hz to 1e6 Hz
    pareto_rows = []
    for g_str in ["1e-4", "1e-2", "1.0", "1e2", "1e4", "1e6"]:
        g_val = arb(g_str)
        eta_val = HBAR * g_val / Delta_n_J  # c_LZ = 1
        tau_c0 = (arb(2) * tau_gap_s ** 2 / g_val) ** (arb(1) / arb(3))
        e_c0 = (arb(3) / arb(2) ** (arb(2) / arb(3))) * eta_val ** (arb(2) / arb(3))
        tau_c1 = (arb(4) * tau_gap_s ** 4 / g_val) ** (arb(1) / arb(5))
        e_c1 = (arb(5) / arb(4) ** (arb(4) / arb(5))) * eta_val ** (arb(4) / arb(5))
        tau_lz = tau_gap_s * (arb(1) / eta_val).log()
        e_lz = eta_val * (arb(1) + (arb(1) / eta_val).log())
        # Optimal separation R* for fixed braid time tau_b = 10 ns
        tau_b_fix = arb("1e-8")
        A_sq = (Delta_n_J * tau_b_fix / (arb(2) * HBAR)) ** 2
        R_star = (xi_n / arb(2)) * (arb(2) * l_B * A_sq / (xi_n * g_val * tau_b_fix)).log()
        pareto_rows.append({
            "Gamma_Hz": g_str,
            "eta_hbarGamma_over_Dn": arb_str(eta_val, 8),
            "tau_star_C0_ns": arb_str(tau_c0 * arb("1e9"), 10),
            "eps_min_C0": arb_str(e_c0, 10),
            "tau_star_C1_ns": arb_str(tau_c1 * arb("1e9"), 10),
            "eps_min_C1": arb_str(e_c1, 10),
            "tau_star_LZ_ns": arb_str(tau_lz * arb("1e9"), 10),
            "eps_min_LZ": arb_str(e_lz, 10),
            "R_star_over_lB_at_10ns": arb_str(R_star / l_B, 8),
            "R_star_nm_at_10ns": arb_str(R_star * arb("1e9"), 8),
        })

    # (d) Pf/aPf domain-wall puddle leakage scaling (Mross 2018, Wang-Vishwanath-Halperin 2018, Lian-Wang 2018)
    # On a 2D network of Pf/aPf domain walls with characteristic puddle diameter l_dw,
    # a neutral Majorana mode percolating at distance R encounters ~ (R / l_dw) junctions;
    # the effective neutral-mode attenuation / domain-wall coupling gives leakage probability
    # P_dw(R) = 1 - exp(-R / l_eq) where l_eq is the neutral-mode thermal equilibration length,
    # while topological protection requires l_dw >> xi_n (else Majorana zero modes hybridize into a thermal metal!).
    # Note: compare domain-wall spacing ratio l_dw / xi_n for threshold suppression exp(-l_dw/xi_n):
    dw_table = []
    for ratio_s in ["2", "5", "10", "15", "20", "30"]:
        rat = arb(ratio_s)
        dw_table.append({
            "l_dw_over_xi_n": ratio_s,
            "l_dw_nm_at_6p72T": arb_str(rat * xi_n * arb("1e9"), 8),
            "puddle_hybridization_exp": arb_str((-rat).exp(), 8),
        })

    return {
        "ramp_smoothness_ref": "Knapp et al., PRX 6, 041003 (2016), arXiv:1601.05790 p.2: C^k amplitude ~ tau^{-(k+1)}, probability ~ tau^{-2(k+1)}",
        "C0_ramp_tau_star": str(tau_star_c0),
        "C0_ramp_eps_min": str(target_c0),
        "C1_ramp_tau_star": str(tau_star_c1),
        "C1_ramp_eps_min": str(target_c1),
        "LZ_tau_star": str(expected_tau_lz),
        "LZ_eps_min": "eta * (1 + ln(1/eta)), eta = hbar*Gamma / (c_LZ * Delta_n)",
        "B_T": "6.72",
        "E_C_K": arb_str(E_C_K, 10),
        "Delta_n_K": arb_str(Delta_n_K, 10),
        "tau_gap_ps": arb_str(tau_gap_s * arb("1e12"), 10),
        "xi_n_nm": arb_str(xi_n * arb("1e9"), 10),
        "pareto_table": pareto_rows,
        "domain_wall_puddle_scaling": dw_table,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "theorem": "T4_majorana_splitting_optimal_braid_and_puddles",
        "precision_dps": 80,
        "cheng2009_integral_audit": verify_cheng2009_integral(),
        "random_phase_and_extreme_value": verify_random_phase_and_extreme_value(),
        "optimal_braid_and_separation": verify_optimal_braid_time_and_separation(),
    }
    out_path = out_dir / "results_t4.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    row0 = res["optimal_braid_and_separation"]["pareto_table"][0]
    print(f"T4_OK Dn_K={res['optimal_braid_and_separation']['Delta_n_K'][:7]} "
          f"eps_min_C0(1e-4Hz)={row0['eps_min_C0'][:10]} "
          f"eps_min_C1(1e-4Hz)={row0['eps_min_C1'][:10]} "
          f"R*(10ns)={row0['R_star_over_lB_at_10ns'][:6]} l_B")


if __name__ == "__main__":
    main()
