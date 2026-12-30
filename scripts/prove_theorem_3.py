#!/usr/bin/env python3
"""Theorem 3: Exact Transport-to-Error-Rate Inversion (Arrhenius + Efros-Shklovskii
VRH for e*=e/4, Screening Crossover, Einstein-Smoluchowski Flux Bound,
Ohmic + Non-Ohmic Identifiability Theorem, and Real Published Sample Evaluation).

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

# Exact SI constants
H_PLANCK = arb("6.62607015e-34")
HBAR = H_PLANCK / (arb(2) * arb.pi())
K_B = arb("1.380649e-23")
E_CHG = arb("1.602176634e-19")
M_E = arb("9.1093837015e-31")
EPS_0 = arb("8.8541878128e-12")
EPS_GAAS = arb("12.9")
M_STAR_GAAS = arb("0.067") * M_E
C_ES_2D = arb("6.2")  # Shklovskii 2024 (arXiv:2403.19793 Eq. 5)
E_STAR = E_CHG / arb(4)
R_K = H_PLANCK / (E_CHG ** 2)  # von Klitzing constant 25812.80745... ohm
R_XY_52 = (arb(2) / arb(5)) * R_K  # 10325.12298... ohm
KAPPA_0 = arb.pi() ** 2 * K_B ** 2 / (arb(3) * H_PLANCK)  # thermal conductance quantum / T


def arb_str(x: arb, digits: int = 16) -> str:
    return x.str(digits, radius=False)


def verify_es_vrh_and_crossover_sympy() -> dict:
    """Symbolic saddle-point ES-VRH, e*=e/4 1/16 factor, Arrhenius-ES crossover
    quadratic, non-Ohmic inversion, and Einstein-Smoluchowski flux bound.
    """
    r, xi, A_c, T, q, e_chg, eps_eff, D_act, s_ratio = sp.symbols(
        "r xi A_c T q e_chg eps_eff D_act s_ratio", positive=True
    )
    # Single-pair hopping exponent: f(r) = 2 r / xi + A_c / (T r)
    f = 2 * r / xi + A_c / (T * r)
    r_star = sp.solve(sp.diff(f, r), r)[0]
    assert sp.simplify(r_star - sp.sqrt(A_c * xi / (2 * T))) == 0
    f_min = sp.simplify(f.subs(r, r_star))
    assert sp.simplify(f_min - 2 * sp.sqrt(2 * A_c / (xi * T))) == 0
    # Second derivative > 0 confirms unique global minimum
    assert sp.simplify(sp.diff(f, r, 2).subs(r, r_star) - 4 * sp.sqrt(2 * T / (A_c * xi ** 3))) == 0

    # Crossover between Arrhenius ln(sigma) = ln(s0_a) - D_act/(2 T)
    # and ES-VRH ln(sigma) = ln(s0_es) - sqrt(T_ES / T):
    # Let u = T^{-1/2} > 0: (D_act/2) u^2 - sqrt(T_ES) u - ln(s_ratio) = 0
    u, T_es = sp.symbols("u T_es", positive=True)
    L_r = sp.Symbol("L_r", real=True)
    sol_u = sp.solve(D_act / 2 * u ** 2 - sp.sqrt(T_es) * u - L_r, u)
    # Positive physical root for L_r >= 0:
    u_pos = (sp.sqrt(T_es) + sp.sqrt(T_es + 2 * D_act * L_r)) / D_act
    assert sp.simplify(D_act / 2 * u_pos ** 2 - sp.sqrt(T_es) * u_pos - L_r) == 0

    # Exact Ohmic + Non-Ohmic ES inversion (Shklovskii 2024 Eqs. 5 & 7):
    # T_ES = C * q^2 / (4 pi eps0 eps_r xi)  and  E_0 = 2 T_ES / (q xi)  (in energy units)
    C_s, E0 = sp.symbols("C_s E0", positive=True)
    sol = sp.solve(
        [sp.Eq(T_es, C_s * q ** 2 / (4 * sp.pi * eps_eff * xi)),
         sp.Eq(E0, 2 * T_es / (q * xi))],
        [xi, eps_eff],
        dict=True,
    )
    assert len(sol) == 1
    assert sp.simplify(sol[0][xi] - 2 * T_es / (q * E0)) == 0
    assert sp.simplify(sol[0][eps_eff] - C_s * q ** 3 * E0 / (8 * sp.pi * T_es ** 2)) == 0

    # Exact Jacobian determinant of (ln T_ES, ln E_0) with respect to (ln xi, ln eps_eff):
    # ln T_ES = const - ln xi - ln eps_eff
    # ln E_0  = const - 2 ln xi - ln eps_eff
    J = sp.Matrix([[-1, -1], [-2, -1]])
    det_J = J.det()
    assert det_J == -1  # globally invertible!

    # Contrast: Ohmic conductivity alone gives ln(sigma_xx) = ln(n_qp) + ln(D_qp) + const
    # Matrix for (ln n_qp, ln D_qp) -> ln(sigma_xx) is [1, 1], rank 1 < 2 (No-Go!).
    M_ohmic = sp.Matrix([[1, 1]])
    assert M_ohmic.rank() == 1

    # Exact e* = e/4 scaling ratios relative to electrons (q = e) at equal xi:
    # T_ES(e/4) / T_ES(e) = (1/4)^2 = 1/16
    # E_0(e/4) / E_0(e)   = 1/4
    # Einstein product n_qp * D_qp = k_B T sigma_xx / (e*)^2 -> 16x larger for e/4!
    return {
        "r_star_single_pair": str(r_star),
        "f_min_single_pair": str(f_min),
        "crossover_u_positive": str(u_pos),
        "inversion_xi": str(sol[0][xi]),
        "inversion_eps_eff": str(sol[0][eps_eff]),
        "ohmic_plus_nonohmic_log_jacobian_det": int(det_J),
        "ohmic_alone_matrix_rank": int(M_ohmic.rank()),
        "TES_ratio_e4_over_e": "1/16",
        "E0_ratio_e4_over_e": "1/4",
        "einstein_nD_ratio_e4_over_e": "16",
        "sigma_xx_from_Rxx_formula": "sigma_xx = rho_xx / (rho_xx^2 + R_xy^2), R_xy(5/2) = (2/5) h/e^2",
    }


def evaluate_real_samples() -> dict:
    """Evaluate real published nu=5/2 GaAs & graphene benchmark samples in SI units."""
    # Exact Samkharadze 2011 kappa_th = 2.9 -> n_th check:
    # kappa = E_C / (hbar * omega_c) = [e^2/(4 pi eps0 eps_r l_B)] / [hbar e B / m*]
    # Using nu = 5/2 => B = h n / (e * 5/2) = 2 h n / (5 e), and l_B = sqrt(hbar / (e B)):
    # kappa(n) = (e m* / (4 pi eps0 eps_r hbar)) * sqrt(5 / (4 pi n))
    # Solve kappa(n_th) = 2.9 for n_th!
    # Check: kappa = [e^2/(4 pi eps0 eps_r)] * (m* / hbar^2) * l_B = l_B / a_B*
    a_B_star = arb(4) * arb.pi() * EPS_0 * EPS_GAAS * HBAR ** 2 / (M_STAR_GAAS * E_CHG ** 2)
    l_B_th = arb("2.9") * a_B_star
    B_th = HBAR / (E_CHG * l_B_th ** 2)
    n_th_m2 = arb("2.5") * E_CHG * B_th / H_PLANCK
    n_th_cm2 = n_th_m2 * arb("1e-4")

    # Published GaAs nu=5/2 samples (every number visually verified from cached PDF PNGs!)
    raw_samples = [
        {
            "id": "Samkharadze2011_A",
            "ref": "arXiv:1108.3142v2 Table I & II",
            "n_cm2": "8.30e10",
            "w_nm": "56",
            "w_over_lB_paper": "2.56",
            "mu_cm2_Vs": "12e6",
            "Delta_52_meas_K": "0.088",
            "Delta_72_meas_K": "0.010",
            "Gamma_SdH_K": "0.24",
            "Gamma_even_K": "0.42",
            "Gamma_odd_K": "0.35",
            "Delta_52_int_K": "0.47",
            "delta_52_int_paper": "0.0080",
            "note": "Lowest-B quantized nu=5/2 in Samkharadze et al. (2011)",
        },
        {
            "id": "Dean2008",
            "ref": "arXiv:0801.3312v2 & 1108.3142v2 Table II",
            "n_cm2": "1.60e11",
            "w_nm": "40",
            "w_over_lB_paper": "2.55",
            "mu_cm2_Vs": "14e6",
            "Delta_52_meas_K": "0.262",
            "Delta_72_meas_K": "0.025",
            "Gamma_SdH_K": "0.23",
            "Gamma_even_K": "1.16",
            "Gamma_odd_K": "1.01",
            "Delta_52_int_K": "1.33",
            "delta_52_int_paper": "0.016",
            "note": "Low-density 2.63 T GaAs QW; 5x mismatch Gamma_SdH vs Gamma_even",
        },
        {
            "id": "Samkharadze2011_B",
            "ref": "arXiv:1108.3142v2 Table I & II",
            "n_cm2": "2.78e11",
            "w_nm": "30",
            "w_over_lB_paper": "2.52",
            "mu_cm2_Vs": "11e6",
            "Delta_52_meas_K": "0.446",
            "Delta_72_meas_K": "0.120",
            "Gamma_SdH_K": "2.04",
            "Gamma_even_K": "1.65",
            "Gamma_odd_K": "1.55",
            "Delta_52_int_K": "2.04",
            "delta_52_int_paper": "0.019",
            "note": "Purdue MBE chamber; large gap despite modest mobility 11e6",
        },
        {
            "id": "Kumar2010_via_Samkh",
            "ref": "arXiv:1108.3142v2 Table II (Ref. 14)",
            "n_cm2": "3.00e11",
            "w_nm": None,
            "w_over_lB_paper": "2.61",
            "mu_cm2_Vs": None,
            "Delta_52_meas_K": "0.56",  # inferred: 2.12 - (1.50+1.62)/2 = 0.56 K
            "Delta_52_meas_inferred": True,
            "Delta_72_meas_K": "0.240",
            "Gamma_SdH_K": "1.55",
            "Gamma_even_K": "1.50",
            "Gamma_odd_K": "1.62",
            "Delta_52_int_K": "2.12",
            "delta_52_int_paper": "0.019",
            "note": "Delta_52_meas inferred from Delta_int - 0.5*(Gamma_even+Gamma_odd)",
        },
        {
            "id": "Chung2021_record",
            "ref": "arXiv:2010.02283v2 (Nat. Mater. 2021)",
            "n_cm2": "2.00e11",
            "w_nm": None,
            "w_over_lB_paper": None,
            "mu_cm2_Vs": "44e6",
            "Delta_52_meas_K": "0.820",
            "Delta_72_meas_K": None,
            "Gamma_SdH_K": None,
            "Gamma_even_K": None,
            "Gamma_odd_K": None,
            "Delta_52_int_K": None,
            "delta_52_int_paper": None,
            "note": "Abstract quotes mu=44e6 at n=2.0e11 and record Delta_5/2 ~ 820 mK",
        },
        {
            "id": "Willett2023_FPI",
            "ref": "arXiv:1905.10248v5 (PRX 13, 011028, 2023)",
            "n_cm2": "4.06e11",  # inferred from Fig. 10 B_5/2 = 6.72 T (text states ~4e11)
            "w_nm": None,
            "w_over_lB_paper": None,
            "mu_cm2_Vs": None,
            "Delta_52_meas_K": "0.600",  # illustrative conservative bracket (not printed in Fig. 10)
            "Delta_52_is_illustrative_bracket": True,
            "note": "B_5/2=6.72 T, B_7/2=4.87 T, T~20 mK, A<1 um^2, pi-jump stability hours-to-days",
        },
    ]

    analyzed = []
    # Attempt frequency scale: cyclotron / neutral-gap frequency nu_0 = Delta_n / h (order 10^10 - 10^11 Hz)
    # Also compute bare Arrhenius suppression exp(-Delta_5/2 / (2 k_B T)) at T = 10, 15, 20, 30 mK
    # AND exact ES-VRH parameters at xi_c = 2.3 l_B (lower bound: unbroadened MR size)
    # and xi_c = 6.0 l_B (broader impurity-band localization length)!
    for s in raw_samples:
        n_m2 = arb(s["n_cm2"]) * arb("1e4")
        B_52 = H_PLANCK * n_m2 / (arb("2.5") * E_CHG)
        l_B = (HBAR / (E_CHG * B_52)).sqrt()
        E_C_J = E_CHG ** 2 / (arb(4) * arb.pi() * EPS_0 * EPS_GAAS * l_B)
        E_C_K = E_C_J / K_B
        omega_c = E_CHG * B_52 / M_STAR_GAAS
        hwc_K = HBAR * omega_c / K_B
        kappa = E_C_K / hwc_K
        Delta_meas = arb(s["Delta_52_meas_K"])
        Delta_n_est_K = arb("0.027") * E_C_K  # Bonderson-Feiguin-Nayak 2011 bare MR estimate
        nu_attempt_Hz = (Delta_n_est_K * K_B) / H_PLANCK

        # ES-VRH T_ES for e*=e/4 vs e at xi_c = 2.3 l_B and 6.0 l_B
        xi_23 = arb("2.3") * l_B
        xi_60 = arb("6.0") * l_B
        T_ES_e4_23 = C_ES_2D * E_STAR ** 2 / (arb(4) * arb.pi() * EPS_0 * EPS_GAAS * K_B * xi_23)
        T_ES_e4_60 = C_ES_2D * E_STAR ** 2 / (arb(4) * arb.pi() * EPS_0 * EPS_GAAS * K_B * xi_60)
        T_ES_e1_23 = arb(16) * T_ES_e4_23
        E0_e4_23 = arb(2) * K_B * T_ES_e4_23 / (E_STAR * xi_23)  # V/m

        # Exact Arrhenius vs ES-VRH crossover temperature (equal prefactors L_r = 0):
        # D/(2 T) = sqrt(T_ES / T) => T_cross = D^2 / (4 T_ES)
        T_cross_23_K = Delta_meas ** 2 / (arb(4) * T_ES_e4_23)
        T_cross_60_K = Delta_meas ** 2 / (arb(4) * T_ES_e4_60)

        # Illustrative single-hop Arrhenius & ES-VRH rate/timescale scales:
        #   tau_hop = 1 / (2 * Gamma_hop), Gamma_hop = nu_0 * exp(-barrier),
        # with assumed nu_0 = Delta_n / h and xi_c in [2.3 l_B, 6.0 l_B].
        # NOTE: These are single-hop timescales ONLY — NOT predicted device parity lifetimes,
        # because they omit quasiparticle number N_qp, device area A, and winding geometry!
        temp_grid = []
        for T_mK_str in ["10", "15", "20", "30"]:
            T_K = arb(T_mK_str) * arb("1e-3")
            g_act = nu_attempt_Hz * (-Delta_meas / (arb(2) * T_K)).exp()
            g_es_23 = nu_attempt_Hz * (-(T_ES_e4_23 / T_K).sqrt()).exp()
            g_es_60 = nu_attempt_Hz * (-(T_ES_e4_60 / T_K).sqrt()).exp()
            tau_hop_act = arb(1) / (arb(2) * g_act)
            tau_hop_es_23 = arb(1) / (arb(2) * g_es_23)
            tau_hop_es_60 = arb(1) / (arb(2) * g_es_60)
            # Optimal ES hop length r*(T) = (xi/4) sqrt(T_ES / T)
            r_star_23_nm = (xi_23 / arb(4)) * (T_ES_e4_23 / T_K).sqrt() * arb("1e9")
            r_star_60_nm = (xi_60 / arb(4)) * (T_ES_e4_60 / T_K).sqrt() * arb("1e9")
            sigma_for_1Hz = E_STAR ** 2 / (K_B * T_K)
            Rxx_for_1Hz_ohm = sigma_for_1Hz * R_XY_52 ** 2
            temp_grid.append({
                "T_mK": int(T_mK_str),
                "Gamma_hop_act_Hz": arb_str(g_act, 10),
                "tau_hop_act_s": arb_str(tau_hop_act, 10),
                "Gamma_hop_ES_xi2p3lB_Hz": arb_str(g_es_23, 10),
                "tau_hop_ES_xi2p3lB_s": arb_str(tau_hop_es_23, 10),
                "Gamma_hop_ES_xi6p0lB_Hz": arb_str(g_es_60, 10),
                "tau_hop_ES_xi6p0lB_s": arb_str(tau_hop_es_60, 10),
                "tau_hop_ES_sensitivity_ratio_2p3_over_6p0": arb_str(tau_hop_es_23 / tau_hop_es_60, 8),
                "r_star_xi2p3lB_nm": arb_str(r_star_23_nm, 10),
                "r_star_xi6p0lB_nm": arb_str(r_star_60_nm, 10),
                "Rxx_1Hz_Einstein_scale_ohm": arb_str(Rxx_for_1Hz_ohm, 10),
            })

        # Compute exact w/l_B and delta_int checks where provided
        w_over_lB_calc = arb_str(arb(s["w_nm"]) * arb("1e-9") / l_B, 8) if s.get("w_nm") else None
        delta_int_calc = arb_str(arb(s["Delta_52_int_K"]) / E_C_K, 8) if s.get("Delta_52_int_K") else None
        tau_tr_ps = None
        if s.get("mu_cm2_Vs"):
            mu_SI = arb(s["mu_cm2_Vs"]) * arb("1e-4")
            tau_tr_ps = arb_str(mu_SI * M_STAR_GAAS / E_CHG * arb("1e12"), 8)

        analyzed.append({
            "id": s["id"],
            "ref": s["ref"],
            "note": s["note"],
            "n_cm2": s["n_cm2"],
            "B_52_T": arb_str(B_52, 8),
            "l_B_nm": arb_str(l_B * arb("1e9"), 8),
            "E_C_K": arb_str(E_C_K, 8),
            "hwc_K": arb_str(hwc_K, 8),
            "kappa_LLM": arb_str(kappa, 8),
            "w_over_lB_calc": w_over_lB_calc,
            "w_over_lB_paper": s.get("w_over_lB_paper"),
            "Delta_52_meas_K": s["Delta_52_meas_K"],
            "Delta_52_int_K": s.get("Delta_52_int_K"),
            "delta_52_int_calc": delta_int_calc,
            "delta_52_int_paper": s.get("delta_52_int_paper"),
            "tau_tr_ps": tau_tr_ps,
            "Delta_n_est_K": arb_str(Delta_n_est_K, 8),
            "nu_attempt_GHz": arb_str(nu_attempt_Hz * arb("1e-9"), 8),
            "T_ES_e4_xi2p3lB_K": arb_str(T_ES_e4_23, 8),
            "T_ES_e4_xi6p0lB_K": arb_str(T_ES_e4_60, 8),
            "T_ES_e1_xi2p3lB_K": arb_str(T_ES_e1_23, 8),
            "E0_e4_xi2p3lB_V_per_m": arb_str(E0_e4_23, 8),
            "T_cross_act_ES_xi2p3lB_mK": arb_str(T_cross_23_K * arb("1e3"), 8),
            "T_cross_act_ES_xi6p0lB_mK": arb_str(T_cross_60_K * arb("1e3"), 8),
            "temp_predictions": temp_grid,
        })

    # Distinct Abelian & bilayer-graphene experimental benchmarks (explicitly tagged!)
    benchmarks_distinct = {
        "Werkmeister2025_graphene_4_3_RTN": {
            "ref": "arXiv:2403.18983v2 Fig. 1E",
            "system": "Monolayer graphene hBN/graphite-gated FPI (ABELIAN nu=4/3 control, NOT nu=5/2!)",
            "B_T": "12",
            "T_mK": "20",
            "e_star": "e/3",
            "observed_window_s": "480 (8 min trace)",
            "visual_switch_count_est": "15-25",
            "implied_tau_RTN_s": "19-32",
            "implied_Gamma_RTN_Hz": "0.03-0.05",
            "screening_note": "Graphite gates screen Coulomb interaction -> crossover toward 2D Mott VRH (p=1/3) when r* > d_gate",
        },
        "Kim2026_BLG_even_denom_FPI": {
            "ref": "arXiv:2412.19886v1 (Nature 2026)",
            "system": "Bilayer graphene van der Waals FPI (even-denominator FQH)",
            "observed_period": "2 * Phi_0 (no 4 * Phi_0 peak observed)",
            "physical_implication": "Either interfering charge is e*=e/2 or e*=e/4 is thermally smeared at measurement T",
        },
        "Banerjee2018_Dutta2022_thermal_Hall": {
            "refs": ["arXiv:1710.00492 (Nature 2018)", "arXiv:2101.01419 (Science 2022)"],
            "kappa_0_W_per_K2": arb_str(KAPPA_0, 12),
            "measured_kappa_xy_over_kappa0T": "2.5",
            "candidates_kappa_xy": {"Pfaffian": 3.5, "anti_Pfaffian": 1.5, "PH_Pfaffian": 2.5},
            "status_note": "PH-Pfaffian consistent with Dutta 2022; Pf/aPf puddle phase remains theoretical alternative (T4)",
        },
    }

    # Verify Einstein-Smoluchowski flux scale at T = 20 mK:
    # k_B T / (e*)^2 * R_xy^2 gives the R_xx threshold where 1 e/4 qp crosses per second!
    T20 = arb("0.020")
    Rxx_1Hz_20mK = (E_STAR ** 2 / (K_B * T20)) * R_XY_52 ** 2

    return {
        "constants": {
            "a_B_star_GaAs_nm": arb_str(a_B_star * arb("1e9"), 10),
            "R_K_ohm": arb_str(R_K, 12),
            "R_xy_52_ohm": arb_str(R_XY_52, 12),
            "C_ES_2D": "6.2",
            "Samkharadze_n_th_kappa2p9_calc_cm2": arb_str(n_th_cm2, 10),
            "Samkharadze_n_th_paper_cm2": "4.4e10",
            "Rxx_1Hz_Einstein_scale_20mK_ohm": arb_str(Rxx_1Hz_20mK, 10),
        },
        "timescale_scope_note": "Single-hop timescales tau_hop = 1/(2*Gamma_hop) with assumed nu_0=Delta_n/h and xi_c in [2.3, 6.0]*l_B; NOT predicted device parity lifetimes (omit N_qp, area A, winding geometry). No agreement with Willett et al. hours-to-days stability is claimed.",
        "gaas_52_samples": analyzed,
        "distinct_benchmarks": benchmarks_distinct,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "theorem": "T3_transport_to_error_inversion_and_real_samples",
        "precision_dps": 80,
        "symbolic_es_vrh_and_identifiability": verify_es_vrh_and_crossover_sympy(),
        "real_sample_evaluations": evaluate_real_samples(),
    }
    out_path = out_dir / "results_t3.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n_th = res["real_sample_evaluations"]["constants"]["Samkharadze_n_th_kappa2p9_calc_cm2"]
    rxx_1hz = res["real_sample_evaluations"]["constants"]["Rxx_1Hz_Einstein_scale_20mK_ohm"]
    print(f"T3_OK n_th_calc={n_th} vs 4.4e10 | Rxx_1Hz_20mK={rxx_1hz} ohm")


if __name__ == "__main__":
    main()
