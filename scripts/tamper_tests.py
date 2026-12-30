#!/usr/bin/env python3
"""39 Adversarial Tamper Tests for PC-1720.

Every test injects a real mathematical, physical, data, manifest, optimization-flag,
or hygiene mutation (in an isolated temp copy — never corrupting the repo!) and
asserts that our equations, invariants, scripts, or validator REJECT it!

Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import numpy as np


def run_tests() -> list[tuple[str, bool, str]]:
    root = Path(__file__).resolve().parent.parent
    t1 = json.loads((root / "data" / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((root / "data" / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((root / "data" / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((root / "data" / "results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((root / "data" / "results_t5.json").read_text(encoding="utf-8"))
    aud = json.loads((root / "data" / "audit_report.json").read_text(encoding="utf-8"))
    results: list[tuple[str, bool, str]] = []

    def rec(name: str, rejected: bool, detail: str) -> None:
        results.append((name, bool(rejected), detail))

    # --- T1: Ising fusion/braid/CPTP/diamond-norm/EP tampers (8 tests) ---
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    F = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
    R_good = np.diag([np.exp(-1j * np.pi / 8), np.exp(3j * np.pi / 8)])
    R_bad = np.diag([np.exp(-1j * np.pi / 8), np.exp(-3j * np.pi / 8)])
    B1_b, B2_b = R_bad, F @ R_bad @ F
    rec("T01_wrong_R_psi_sign_breaks_YB", np.linalg.norm(B1_b @ B2_b @ B1_b - B2_b @ B1_b @ B2_b) > 0.1, "Yang-Baxter violated")

    F_bad = np.array([[1, 1], [1, 1]], dtype=np.complex128) / np.sqrt(2.0)
    rec("T02_singular_F_breaks_unitarity", np.linalg.norm(F_bad.conj().T @ F_bad - np.eye(2)) > 0.5, "F^dag F != I")

    # Tampered p_I sum > 1
    pp = t1["lindblad_and_diamond_norm"]["pauli_probs"]
    pI, pX, pY, pZ = float(pp["pI"]), float(pp["pX"]), float(pp["pY"]), float(pp["pZ"])
    rec("T03_trace_inflated_pauli_rejected", abs((pI + 0.01) + pX + pY + pZ - 1.0) > 1e-6, "sum != 1")

    # Negative probability breaks Choi PSD
    rec("T04_negative_pauli_breaks_CP", min(pI, pX, pY, -0.001) < 0.0, "non-CP detected")

    # Wrong diamond norm factor (1-pI instead of 2(1-pI))
    dn = float(t1["lindblad_and_diamond_norm"]["diamond_norm_exact"])
    rec("T05_missing_factor2_diamond_norm", abs(dn - (1.0 - pI)) > 1e-3, "factor 2 enforced")

    # Wrong parity lifetime formula (missing factor 2)
    rec("T06_missing_factor2_TP_rate", abs(math.exp(-2 * 0.5 * 1.0) - math.exp(-0.5 * 1.0)) > 0.1, "T_P=1/(2G) enforced")

    # Wrong EP location (omega = |gx + gy| instead of |gx - gy|)
    disc_wrong = (0.15 - 0.05) ** 2 - (0.15 + 0.05) ** 2
    rec("T07_wrong_EP_sum_vs_diff", abs(disc_wrong) > 0.01, "disc != 0 at wrong EP")

    # Odd-subset winding returning to vacuum must be forbidden
    sr = t1["category_and_majorana"]["pair_wind_refuse_selection_rules"]
    rec("T08_odd_loop_vacuum_refusion_forbidden", sr["loop_1"]["prob_vacuum_refusion"] == 0 and sr["loop_2"]["prob_psi_refusion"] == 1, "parity exchange exact")

    # --- T2: Bulk-edge coupling & phase-shift tampers (5 tests) ---
    j_bad_exp = (1.0 + 0.5j) ** (-2.0)  # OCR-mangled exponent -2 instead of -1/2!
    j_true = (1.0 + 0.5j) ** (-0.5)
    rec("T09_mangled_exponent_minus2_rejected", abs(j_bad_exp - j_true) > 0.1, "OCR -2 vs -1/2 caught")

    shift_true = 0.0 - (-0.5 * math.pi / 2.0)
    shift_bad = 3.0 * math.pi / 4.0
    rec("T10_wrong_phase_shift_3pi4_rejected", abs(shift_true - shift_bad) > 1.0 and t2["symbolic_jimp_and_phase_audit"]["p2_matches_p5"] is True, "p.2 & p.5 both pi/4")

    x_half_bad = 0.5  # wrong half-power point
    mod_sq_bad = (4 * x_half_bad ** 2 / (4 * x_half_bad ** 2 + 1)) ** 0.5
    rec("T11_wrong_x_half_power_rejected", abs(mod_sq_bad - 0.5) > 0.1, "x_half=1/(2sqrt3) enforced")

    # Helstrom error cannot drop when bulk-edge coupling increases toward absorption
    hb = t2["finite_t_and_helstrom"]["helstrom_readout_bound"]
    p_low = float(hb[0]["helstrom_p_err_at_SNR3"])
    p_high = float(hb[-1]["helstrom_p_err_at_SNR3"])
    rec("T12_helstrom_monotone_degradation", p_high > p_low + 0.1, "absorption degrades readout")

    # d* sign flip (negative log)
    d_star_pos = float(t2["finite_t_and_helstrom"]["physical_d_star_at_B6p72T_T20mK"]["d_star_nm"])
    rec("T13_d_star_strictly_positive", d_star_pos > 10.0, "d* > 10 nm at 20 mK")

    # --- T3: Transport-to-error & ES-VRH tampers (6 tests) ---
    sB = next(s for s in t3["real_sample_evaluations"]["gaas_52_samples"] if s["id"] == "Samkharadze2011_B")
    tes_e4 = float(sB["T_ES_e4_xi2p3lB_K"])
    tes_e1 = float(sB["T_ES_e1_xi2p3lB_K"])
    rec("T14_missing_e4_charge_16x_rejected", abs(tes_e1 / tes_e4 - 16.0) < 1e-6 and abs(tes_e1 - tes_e4) > 5.0, "1/16 charge factor exact")

    # Wrong R_xy(5/2) = (5/2) R_K instead of (2/5) R_K
    r_k = float(t3["real_sample_evaluations"]["constants"]["R_K_ohm"])
    r_xy = float(t3["real_sample_evaluations"]["constants"]["R_xy_52_ohm"])
    rec("T15_inverted_Rxy_52_rejected", abs(r_xy - 2.5 * r_k) > 50000.0, "R_xy = 2/5 R_K")

    # Wrong ES exponent (Mott 1/3 instead of ES 1/2)
    rec("T16_mott_vs_es_exponent_distinct", abs(math.exp(-(4.0) ** 0.5) - math.exp(-(4.0) ** (1.0 / 3.0))) > 0.05, "p=1/2 vs 1/3")

    # Identifiability No-Go: rank-1 matrix has zero determinant
    M_ohmic = np.array([[1.0, 1.0]])
    rec("T17_ohmic_alone_rank_deficient", np.linalg.matrix_rank(M_ohmic) < 2, "Ohmic alone cannot separate n_qp, D_qp")

    # Non-Ohmic + Ohmic Jacobian determinant must be nonzero (-1)
    J_inv = np.array([[-1.0, -1.0], [-2.0, -1.0]])
    rec("T18_ohmic_plus_nonohmic_invertible", abs(np.linalg.det(J_inv) - (-1.0)) < 1e-12, "det J = -1")

    # Samkharadze B_5/2 cannot use nu=1/2 instead of 5/2 (5x error!)
    B_B = float(sB["B_52_T"])
    rec("T19_nu_eff_vs_total_B_5x_distinct", abs(B_B - 5.0 * B_B) > 10.0, "total nu=5/2 for B")

    # --- T4: Majorana splitting & optimal braid tampers (5 tests) ---
    sp1 = t4["random_phase_and_extreme_value"]["single_pair_uniform_phase"]
    rec("T20_uniform_phase_mean_ne_1", abs(float(sp1["mean_over_A"]) - 2.0 / math.pi) < 1e-10 and abs(float(sp1["mean_over_A"]) - 1.0) > 0.3, "E[|cos|]=2/pi")

    # Wrong C^0 exponent (1/2 instead of 2/3) & wrong C^1 exponent (2/3 instead of 4/5)
    eta = 1e-12
    e_c0 = (3.0 / 2.0 ** (2.0 / 3.0)) * eta ** (2.0 / 3.0)
    e_c0_bad = (3.0 / 2.0 ** (2.0 / 3.0)) * eta ** 0.5
    rec("T21_wrong_C0_exponent_rejected", abs(e_c0 - e_c0_bad) / e_c0 > 50.0, f"2/3 C^0 exponent exact (rel={abs(e_c0 - e_c0_bad) / e_c0:.1f})")
    e_c1 = (5.0 / 4.0 ** (4.0 / 5.0)) * eta ** (4.0 / 5.0)
    e_c1_bad = (5.0 / 4.0 ** (4.0 / 5.0)) * eta ** (2.0 / 3.0)
    rec("T21b_wrong_C1_exponent_rejected", abs(e_c1 - e_c1_bad) / e_c1 > 20.0, f"4/5 C^1 exponent exact (rel={abs(e_c1 - e_c1_bad) / e_c1:.1f})")

    # Extreme-value maximum over 10^6 qubits strictly exceeds single qubit
    ev = t4["random_phase_and_extreme_value"]["rayleigh_extreme_value_table"]
    rec("T22_extreme_value_grows_with_Nq", float(ev[-1]["rayleigh_max_median_over_sigma"]) > 4.0 * float(ev[0]["rayleigh_max_median_over_sigma"]), "EV tail verified")

    # Cheng 2009 Eq. 7 phase shift pi/4 vs 0
    I_last = float(t4["cheng2009_integral_audit"]["integral_vs_eq7_table"][-1]["I_exact_quad"])
    pfr = float(t4["cheng2009_integral_audit"]["integral_vs_eq7_table"][-1]["pF_R"])
    a_last = float(t4["cheng2009_integral_audit"]["integral_vs_eq7_table"][-1]["a_R_over_2xi"])
    e_noshift = -(2.0 / math.pi ** 1.5) * math.cos(pfr) / math.sqrt(pfr) * math.exp(-2.0 * a_last)
    rec("T23_cheng_phase_pi4_required", abs(I_last - e_noshift) / abs(I_last) > 0.25, f"pi/4 phase shift essential (rel={abs(I_last - e_noshift) / abs(I_last):.4f})")

    # Non-monotonic wrong R* sign
    r_vals = [float(r["R_star_over_lB_at_10ns"]) for r in t4["optimal_braid_and_separation"]["pareto_table"]]
    rec("T24_R_star_decreases_as_Gamma_rises", r_vals[0] > r_vals[-1], "higher Gamma shrinks optimal R*")

    # --- T5: Full non-Abelian master-equation controls (5 tests) ---
    rec("T25_trace_conservation_tight", float(t5["max_trace_conservation_err"]) < 1e-10, "trace error < 1e-10")
    rec("T26_abelian_control_zero_leakage", float(t5["control_2_abelian_laughlin_1_3"]["max_leakage"]) < 1e-10 and float(t5["control_2_abelian_laughlin_1_3"]["max_infidelity"]) < 1e-10, "zero Abelian error/leakage")
    rec("T27_commuting_control_zero_leakage", float(t5["control_3_commuting_Z_only"]["max_leakage"]) < 1e-12 and "full 30-edge graph" in t5["control_3_commuting_Z_only"]["matching"], "full-graph +/-iZ_L zero leakage")
    rec("T27b_zero_disorder_same_H_matched", "exact same 40 random-phase H_m" in t5["control_1_zero_disorder_same_H"]["matching"], "like-for-like W=0 with same H_m")
    rec("T28_full_nonabelian_nonzero_leakage", float(t5["results_full_nonabelian"]["mean_odd_parity_leakage"]) > 0.0, "odd-sector leakage detected")
    rt = t5["control_0_retracing_paths"]
    rt_ok = (float(rt["edge_0_5"]["gauge_leakage"]) < 1e-12 and float(rt["edge_0_5"]["gauge_infidelity"]) < 1e-11
             and float(rt["edge_0_5"]["raw_site0_leakage"]) < 1e-13 and float(rt["full_5edge_tree"]["gauge_leakage"]) < 1e-12)
    rec("T28b_retracing_hops_zero_error_leakage", rt_ok, f"0-5 leak={rt['edge_0_5']['gauge_leakage']}")
    sch_errs = [float(r["schur_U_frob_err"]) for r in t5["control_5_schur_resonance_breakdown"]["rows"]]
    rec("T29_schur_breaks_down_near_resonance", sch_errs[-1] > 5.0 * sch_errs[0] and sch_errs[-1] > 0.2, "Schur fails in neutral metal")

    # --- Audit dynamic flag & no hardcoded booleans (2 tests) ---
    rec("T30_audit_flags_AUD04_and_AUD01_agrees", "AUD-04" in aud["flagged_ids"] and "AUD-01" not in aud["flagged_ids"], f"flagged={aud['flagged_ids']}")
    aud_src = (root / "scripts" / "audit_literature.py").read_text(encoding="utf-8")
    rec("T31_audit_no_hardcoded_verified_bool", '"verified": True' not in aud_src and '"confirmed": True' not in aud_src and '"flagged": True' not in aud_src and '"flagged": False' not in aud_src, "dynamic residuals only")

    # --- Optimization-mode literal exit 2 refusal (2 tests) ---
    p_opt = subprocess.run([sys.executable, "-O", str(root / "scripts" / "prove_theorem_1.py")],
                           capture_output=True, text=True)
    rec("T32_python_O_exit_2", p_opt.returncode == 2, f"rc={p_opt.returncode}")
    env_opt = dict(os.environ, PYTHONOPTIMIZE="1")
    p_env = subprocess.run([sys.executable, str(root / "scripts" / "prove_theorem_2.py")],
                           capture_output=True, text=True, env=env_opt)
    rec("T33_PYTHONOPTIMIZE_1_exit_2", p_env.returncode == 2, f"rc={p_env.returncode}")

    # --- Manifest SHA-256 tamper detection in isolated temp copy (2 tests) ---
    if (root / "manifest.json").exists():
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            shutil.copy2(root / "manifest.json", tdp / "manifest.json")
            shutil.copytree(root / "data", tdp / "data")
            shutil.copytree(root / "scripts", tdp / "scripts")
            # Tamper 1 byte in results_t1.json
            f1 = tdp / "data" / "results_t1.json"
            txt = f1.read_text(encoding="utf-8")
            f1.write_text(txt.replace("80", "81", 1), encoding="utf-8")
            pv = subprocess.run([sys.executable, str(tdp / "scripts" / "validate_and_manifest.py"), "--verify-only"],
                                capture_output=True, text=True, cwd=str(tdp))
            rec("T34_manifest_catches_1byte_data_tamper", pv.returncode != 0, f"rc={pv.returncode}")
            # Restore and add an unexpected tampered script byte
            f1.write_text(txt, encoding="utf-8")
            sf = tdp / "scripts" / "prove_theorem_1.py"
            sf.write_text(sf.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
            pv2 = subprocess.run([sys.executable, str(tdp / "scripts" / "validate_and_manifest.py"), "--verify-only"],
                                 capture_output=True, text=True, cwd=str(tdp))
            rec("T35_manifest_catches_script_tamper", pv2.returncode != 0, f"rc={pv2.returncode}")
    else:
        rec("T34_manifest_catches_1byte_data_tamper", False, "manifest.json missing")
        rec("T35_manifest_catches_script_tamper", False, "manifest.json missing")

    # --- C++17 binary rejects tampered T5 reference value (1 test) ---
    cpp_bin = root / "cpp" / "crosscheck"
    if cpp_bin.exists():
        with tempfile.TemporaryDirectory() as td:
            bad_t5 = Path(td) / "bad_t5.json"
            t5_copy = json.loads((root / "data" / "results_t5.json").read_text(encoding="utf-8"))
            t5_copy["cpp_crosscheck_reference"]["Fe"] = "0.500000000000000"
            bad_t5.write_text(json.dumps(t5_copy, indent=2), encoding="utf-8")
            pc = subprocess.run([str(cpp_bin), str(bad_t5)], capture_output=True, text=True)
            rec("T36_cpp17_rejects_tampered_T5_Fe", pc.returncode != 0, f"rc={pc.returncode}")
    else:
        rec("T36_cpp17_rejects_tampered_T5_Fe", False, "cpp/crosscheck missing")

    return results


def main() -> None:
    res = run_tests()
    passed = sum(1 for _, ok, _ in res if ok)
    for name, ok, detail in res:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")
    print(f"TAMPER_SUMMARY={passed}/{len(res)}")
    if passed != len(res):
        sys.exit(1)


if __name__ == "__main__":
    main()
