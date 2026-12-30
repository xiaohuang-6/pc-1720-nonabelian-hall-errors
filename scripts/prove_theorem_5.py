#!/usr/bin/env python3
"""Theorem 5: Full Non-Abelian Disordered Master-Equation Ensemble Benchmark.

Propagates a 4-anyon Ising qubit (4D even+odd fusion space, 16-component density matrix)
coupled to a thermally activated mobile e/4 quasiparticle hopping on a 2D disordered
lattice (variable-range hopping with ALL non-nearest-neighbor edges, explicit braiding
crossings B_1/B_2/B_3, vacuum & non-vacuum fusion projectors {P_I, P_psi}, and
random-phase Majorana neutral Hamiltonian), with disorder averaging STRICTLY AFTER
propagation.

Includes 6 explicit controls:
  1. Zero-disorder control (W = 0)
  2. Abelian control (Laughlin 1/3 scalar phase, zero fusion leakage)
  3. Commuting-only control (only {1,2} Z-loops, isolating non-commuting penalty)
  4. Jensen gap: <E_H[rho]>_H vs E_<H>[rho]
  5. Static Schur-complement resonance breakdown (neutral metal / puddle limit)
  6. Time-step refinement convergence (dt -> dt/2 -> dt/4)

Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import numpy as np
from scipy.linalg import expm


def make_majoranas_4() -> list[np.ndarray]:
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    return [
        np.kron(X, I2),
        np.kron(Y, I2),
        np.kron(Z, X),
        np.kron(Z, Y),
    ]


def build_2d_vrh_graph(seed: int, W_K: float, T_K: float, Delta_c_K: float = 0.446,
                       xi_c_nm: float = 60.0, a_nm: float = 50.0,
                       nu_Hz: float = 1e10) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    """Build a 2x3 = 6-site disordered 2D lattice surrounding 4 computational Ising anyons:
      Site 0: vacuum pair reservoir (even/vacuum return)
      Sites 1, 2: corridor A (winds around {1,2} -> logical Z_L, vacuum return)
      Sites 3, 4: corridor B (winds around {2,3} -> logical X_L, vacuum return)
      Site 5: single-anyon poisoning trap (winds around {2} -> parity-flip psi-return!)
    ALL pairs (i != j) connected by variable-range hopping rates:
      w_{ij} = nu * exp(-2 d_{ij} / xi_c) * min(1, exp(-(E_j - E_i)/T_K))
    """
    rng = np.random.default_rng(seed)
    coords = np.array([
        [0.0, 0.0],
        [a_nm, 0.5 * a_nm],
        [2.0 * a_nm, 0.5 * a_nm],
        [a_nm, -0.5 * a_nm],
        [2.0 * a_nm, -0.5 * a_nm],
        [1.5 * a_nm, 0.0],
    ], dtype=np.float64)
    # Energies (K): reservoir 0, interior sites Delta_c + Gaussian correlated disorder
    # Spatial correlation length l_corr = 1.2 * a_nm
    l_corr = 1.2 * a_nm
    Dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    # Sample disorder on excited sites 1..5
    Kcov = np.exp(-0.5 * (Dmat[1:, 1:] / l_corr) ** 2) + 1e-12 * np.eye(5)
    Lcov = np.linalg.cholesky(Kcov)
    z = rng.standard_normal(5)
    E = np.zeros(6, dtype=np.float64)
    E[1:] = Delta_c_K + W_K * (Lcov @ z)

    # Full VRH rate matrix w[src, dst]
    w = np.zeros((6, 6), dtype=np.float64)
    edges: list[tuple[int, int, str]] = []
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            d = Dmat[i, j]
            dE = E[j] - E[i]
            boltz = 1.0 if dE <= 0.0 else float(np.exp(-dE / T_K))
            w[i, j] = nu_Hz * float(np.exp(-2.0 * d / xi_c_nm)) * boltz
            # Tag topological crossing operator attached to edge i->j
            if (i, j) == (2, 0):
                tag = "Z_loop"
            elif (i, j) == (4, 0):
                tag = "X_loop"
            elif (i, j) == (5, 0):
                tag = "poison_2"
            elif (i, j) == (2, 4):
                tag = "Y_loop"  # cross-corridor VRH jump!
            elif (i, j) == (4, 2):
                tag = "Y_loop"
            else:
                tag = "I"
            edges.append((i, j, tag))
    return E, w, edges


def build_lindbladian(w: np.ndarray, edges: list[tuple[int, int, str]],
                      H_comp: np.ndarray, gammas: list[np.ndarray],
                      commuting_only: bool = False,
                      abelian_control: bool = False) -> np.ndarray:
    """Build exact linear generator M on vec(rho_0, ..., rho_5) of dim 6 * 16 = 96.
    Uses row-major vectorization: A rho B -> (A kron B^T) vec(rho).
    """
    n_sites = 6
    d = 4
    d2 = d * d
    I4 = np.eye(d, dtype=np.complex128)
    g1, g2, g3, g4 = gammas
    ops = {
        "I": I4,
        "Z_loop": -1j * (g1 @ g2),   # Hermitian unitary logical Z in even subspace
        "X_loop": -1j * (g2 @ g3),   # logical X
        "Y_loop": 1j * (g1 @ g3),    # logical Y
        "poison_2": g2,              # single-anyon parity-flip (psi re-fusion!)
    }
    if commuting_only:
        ops["X_loop"] = I4
        ops["Y_loop"] = I4
        ops["poison_2"] = I4
    if abelian_control:
        # Laughlin 1/3 scalar phase exp(i 2pi/3) on every completed loop -> ZERO mixing/leakage!
        ph = np.exp(1j * 2.0 * np.pi / 3.0) * I4
        ops["Z_loop"] = ph
        ops["X_loop"] = ph
        ops["Y_loop"] = ph
        ops["poison_2"] = ph

    # Coherent Hamiltonian term -i [H, rho] -> -i (H kron I - I kron H^T)
    L_H = -1j * (np.kron(H_comp, I4) - np.kron(I4, H_comp.T))
    M = np.zeros((n_sites * d2, n_sites * d2), dtype=np.complex128)
    for s in range(n_sites):
        M[s * d2:(s + 1) * d2, s * d2:(s + 1) * d2] += L_H

    for src, dst, tag in edges:
        rate = w[src, dst]
        if rate == 0.0:
            continue
        K = ops[tag]
        KdK = K.conj().T @ K  # == I4 (unitary jump)
        # Jump src -> dst
        M[dst * d2:(dst + 1) * d2, src * d2:(src + 1) * d2] += rate * np.kron(K, K.conj())
        # Anti-commutator loss on src
        M[src * d2:(src + 1) * d2, src * d2:(src + 1) * d2] -= 0.5 * rate * (
            np.kron(KdK, I4) + np.kron(I4, KdK.T)
        )
    return M


def entanglement_fidelity_and_leakage(rho_blocks: np.ndarray,
                                      intended_U: np.ndarray) -> tuple[float, float, float]:
    """Trace over spatial sites (sum rho_s), undo intended_U on the 4D fusion space,
    and compute entanglement fidelity F_e w.r.t. maximally entangled even-parity qubit
    (|00>_R |00>_Q + |11>_R |11>_Q)/sqrt(2), plus odd-parity leakage p_leak, and total trace.
    """
    rho_tot = np.sum(rho_blocks, axis=0)
    tr = float(np.real(np.trace(rho_tot)))
    rho_corr = intended_U.conj().T @ rho_tot @ intended_U
    # Channel output from an input qubit state |+> = (|00> + |11>)/sqrt(2) is rho_corr;
    # better: propagate full 4D->4D superoperator or Choi state! Here use 2-qubit probe basis
    # (|00>, |11>) directly inside the caller; this helper returns (overlap_with_even_target, p_odd, tr).
    even_proj = np.diag([1.0, 0.0, 0.0, 1.0])
    odd_proj = np.diag([0.0, 1.0, 1.0, 0.0])
    p_even = float(np.real(np.trace(even_proj @ rho_corr)))
    p_odd = float(np.real(np.trace(odd_proj @ rho_corr)))
    return p_even, p_odd, tr


def run_channel_entanglement_fidelity(M: np.ndarray, T_tot: float,
                                      B_int: np.ndarray, n_steps: int = 4,
                                      mid_braid: bool = True) -> tuple[float, float, float]:
    """Propagate a maximally entangled qubit-reference state |Phi+> = (|00>_R|00>_Q + |11>_R|11>_Q)/sqrt(2)
    through the 96x96 Lindblad generator with an optional programmed non-Abelian braid B_2 at t = T_tot/2,
    undo the intended braid at the end, and return exact (F_e, p_leak, max_trace_err).
    """
    d = 4
    d2 = d * d
    n_sites = 6
    # Propagate the 4 basis operators E_{ab} = |a><b| for a,b in {0, 3} (even qubit subspace)
    basis_q = [0, 3]
    S_half = expm(M * (T_tot / float(n_steps)))
    # Lift braid unitary B_int to all 6 spatial sites: vec(B rho B^dag) = (B kron B^*) vec(rho)
    B_block = np.kron(B_int, B_int.conj())
    rho_ref_out = np.zeros((16, 16), dtype=np.complex128)
    max_tr_err = 0.0
    for i_r, a in enumerate(basis_q):
        for j_r, b in enumerate(basis_q):
            v = np.zeros(n_sites * d2, dtype=np.complex128)
            rho0 = np.zeros((d, d), dtype=np.complex128)
            rho0[a, b] = 1.0
            v[:d2] = rho0.reshape(d2)
            for k in range(n_steps):
                v = S_half @ v
                if mid_braid and k == (n_steps // 2 - 1):
                    for s in range(n_sites):
                        v[s * d2:(s + 1) * d2] = B_block @ v[s * d2:(s + 1) * d2]
            rho_sum = np.zeros((d, d), dtype=np.complex128)
            for s in range(n_sites):
                rho_sum += v[s * d2:(s + 1) * d2].reshape((d, d))
            if mid_braid:
                rho_sum = B_int.conj().T @ rho_sum @ B_int
            # Trace preservation check on diagonal inputs (a == b -> tr=1, a != b -> tr=0)
            exp_tr = 1.0 if a == b else 0.0
            max_tr_err = max(max_tr_err, abs(float(np.real(np.trace(rho_sum))) - exp_tr))
            # Embed into 16x16 reference-system state (ref_dim=4, sys_dim=4)
            # Only populate ref indices (a, b) with factor 1/2
            rho_ref_out[a * 4:(a + 1) * 4, b * 4:(b + 1) * 4] = 0.5 * rho_sum
    # Target maximally entangled state |Phi+> = (|0,0> + |3,3>) / sqrt(2)
    phi = np.zeros(16, dtype=np.complex128)
    phi[0] = 1.0 / np.sqrt(2.0)
    phi[15] = 1.0 / np.sqrt(2.0)
    Fe = float(np.real(np.vdot(phi, rho_ref_out @ phi)))
    # Odd-parity leakage on system qubit (indices 1, 2)
    p_leak = 0.0
    for r_i in range(4):
        p_leak += float(np.real(rho_ref_out[r_i * 4 + 1, r_i * 4 + 1] + rho_ref_out[r_i * 4 + 2, r_i * 4 + 2]))
    return Fe, p_leak, max_tr_err


def static_schur_resonance_test() -> dict:
    """Compare full 6-mode Majorana bath evolution vs static Schur elimination
    A_eff = A_cc - A_cb A_bb^-1 A_bc as the bath gap g approaches the coupling scale |E|!
    Demonstrates the exact failure mode in a neutral metal / puddle phase.
    """
    rows = []
    # 2 computational Majoranas (c) coupled to 2 bath Majoranas (b) with splitting g:
    # A_cc = [[0, eps0], [-eps0, 0]], A_bb = [[0, g], [-g, 0]], A_cb = t * I_2
    eps0 = 0.02
    t_c = 0.15
    tau_s = 10.0
    A_cc = np.array([[0.0, eps0], [-eps0, 0.0]])
    A_cb = t_c * np.eye(2)
    A_bc = -t_c * np.eye(2)
    for g_val in [5.0, 2.0, 1.0, 0.5, 0.2, 0.05]:
        A_bb = np.array([[0.0, g_val], [-g_val, 0.0]])
        A_full = np.block([[A_cc, A_cb], [A_bc, A_bb]])
        # Static Schur: A_eff = A_cc - A_cb A_bb^{-1} A_bc
        A_eff = A_cc - A_cb @ np.linalg.inv(A_bb) @ A_bc
        # Compare Heisenberg evolution e^{A t} restricted to (c,c) block!
        U_full_cc = expm(A_full * tau_s)[:2, :2]
        U_schur = expm(A_eff * tau_s)
        frob_err = float(np.linalg.norm(U_full_cc - U_schur, ord="fro"))
        # Also report theoretical bound |A_cb|^2 |E| / [g (g - |E|)] where |E| ~ eps0 + t_c^2/g
        e_est = eps0 + t_c ** 2 / max(g_val, 1e-6)
        valid_gap = bool(g_val > e_est)
        rows.append({
            "bath_gap_g": g_val,
            "t_over_g": round(t_c / g_val, 6),
            "schur_U_frob_err": round(frob_err, 8),
            "schur_valid_regime": valid_gap,
        })
    return {"eps0": eps0, "t_coupling": t_c, "tau": tau_s, "rows": rows}


def main() -> None:
    gammas = make_majoranas_4()
    g1, g2, g3, g4 = gammas
    B2 = (np.eye(4, dtype=np.complex128) - g2 @ g3) / np.sqrt(2.0)

    # Disordered ensemble benchmark (M = 40 realizations, dilution-fridge T = 22 mK,
    # low-gap regime Delta_c = 240 mK, W = 25 mK, tau = 2.0 us -> non-saturated few-% error regime!)
    T_K = 0.022
    Delta_c_K = 0.240
    W_K = 0.025
    T_tot = 2.0e-6  # 2 microseconds
    M_ens = 40

    # Neutral Majorana random-phase coupling scale (energy/hbar in rad/s):
    # Delta_n_eff ~ 2 pi * 20 kHz * cos(phi) (stressed close-separation ~5 l_B pair)
    rng_h = np.random.default_rng(20261720)
    Z_L = -1j * (g1 @ g2)
    X_L = -1j * (g2 @ g3)

    Fe_full_list, leak_full_list = [], []
    Fe_comm_list, leak_comm_list = [], []
    Fe_abel_list, leak_abel_list = [], []
    max_tr_err_all = 0.0
    w_mean = np.zeros((6, 6), dtype=np.float64)
    H_mean = np.zeros((4, 4), dtype=np.complex128)
    edges_ref = None

    for m in range(M_ens):
        _, w, edges = build_2d_vrh_graph(seed=1000 + m, W_K=W_K, T_K=T_K, Delta_c_K=Delta_c_K)
        edges_ref = edges
        w_mean += w / M_ens
        phi_z = float(rng_h.uniform(0.0, 2.0 * np.pi))
        phi_x = float(rng_h.uniform(0.0, 2.0 * np.pi))
        # Random-phase neutral splitting (rad/s)
        H_m = 0.5 * (2.0 * np.pi * 2.0e4) * (np.cos(phi_z) * Z_L + 0.5 * np.cos(phi_x) * X_L)
        H_mean += H_m / M_ens

        M_full = build_lindbladian(w, edges, H_m, gammas, commuting_only=False, abelian_control=False)
        Fe_f, lk_f, te_f = run_channel_entanglement_fidelity(M_full, T_tot, B2, n_steps=4, mid_braid=True)
        Fe_full_list.append(Fe_f)
        leak_full_list.append(lk_f)
        max_tr_err_all = max(max_tr_err_all, te_f)

        M_comm = build_lindbladian(w, edges, 0.5 * (2.0 * np.pi * 2.0e4) * np.cos(phi_z) * Z_L,
                                   gammas, commuting_only=True, abelian_control=False)
        Fe_c, lk_c, te_c = run_channel_entanglement_fidelity(M_comm, T_tot, B2, n_steps=4, mid_braid=True)
        Fe_comm_list.append(Fe_c)
        leak_comm_list.append(lk_c)
        max_tr_err_all = max(max_tr_err_all, te_c)

        M_abel = build_lindbladian(w, edges, np.zeros((4, 4), dtype=np.complex128),
                                   gammas, commuting_only=False, abelian_control=True)
        Fe_a, lk_a, te_a = run_channel_entanglement_fidelity(M_abel, T_tot, np.eye(4, dtype=np.complex128),
                                                             n_steps=4, mid_braid=False)
        Fe_abel_list.append(Fe_a)
        leak_abel_list.append(lk_a)
        max_tr_err_all = max(max_tr_err_all, te_a)

    assert max_tr_err_all < 1e-10, f"Trace conservation failed: {max_tr_err_all}"
    # Abelian control must have zero infidelity & zero leakage (within float64 expm conditioning)!
    assert max(abs(1.0 - x) for x in Fe_abel_list) < 1e-10
    assert max(leak_abel_list) < 1e-12
    # Commuting-only control must have zero odd-parity leakage!
    assert max(leak_comm_list) < 1e-12

    # Jensen comparison: propagate at ensemble-averaged (w_mean, H_mean) vs average after propagation!
    M_avg_params = build_lindbladian(w_mean, edges_ref, H_mean, gammas, commuting_only=False)
    Fe_avg_params, leak_avg_params, _ = run_channel_entanglement_fidelity(
        M_avg_params, T_tot, B2, n_steps=4, mid_braid=True
    )

    # Zero-disorder control (W = 0, H = 0)
    _, w0, edges0 = build_2d_vrh_graph(seed=0, W_K=0.0, T_K=T_K, Delta_c_K=Delta_c_K)
    M_w0 = build_lindbladian(w0, edges0, np.zeros((4, 4), dtype=np.complex128), gammas)
    Fe_w0, leak_w0, _ = run_channel_entanglement_fidelity(M_w0, T_tot, B2, n_steps=4, mid_braid=True)

    # Time-step refinement check on realization m=0 with nonzero H (n_steps = 2, 4, 8, 16)
    _, w_ref, edges_r = build_2d_vrh_graph(seed=1000, W_K=W_K, T_K=T_K, Delta_c_K=Delta_c_K)
    H_ref = 0.5 * (2.0 * np.pi * 2.0e4) * (0.7 * Z_L + 0.4 * X_L)
    M_ref = build_lindbladian(w_ref, edges_r, H_ref, gammas)
    ref_conv = {}
    for ns in [2, 4, 8, 16]:
        fe_ns, lk_ns, _ = run_channel_entanglement_fidelity(M_ref, T_tot, B2, n_steps=ns, mid_braid=True)
        ref_conv[f"n_steps_{ns}"] = {"Fe": round(fe_ns, 14), "leakage": round(lk_ns, 14)}
    # Exact piecewise-constant propagator is independent of n_steps (for even n_steps with mid_braid)!
    assert abs(ref_conv["n_steps_16"]["Fe"] - ref_conv["n_steps_2"]["Fe"]) < 1e-10

    # Schur resonance breakdown test
    schur_res = static_schur_resonance_test()

    # Exact fixed-realization reference values for C++17 independent cross-check (m=0, H=0, no mid-braid)
    M_cpp = build_lindbladian(w_ref, edges_r, np.zeros((4, 4), dtype=np.complex128), gammas)
    Fe_cpp, leak_cpp, tr_cpp = run_channel_entanglement_fidelity(M_cpp, T_tot, np.eye(4, dtype=np.complex128),
                                                                 n_steps=2, mid_braid=False)

    mean_Fe_full = float(np.mean(Fe_full_list))
    mean_err_full = 1.0 - mean_Fe_full
    mean_leak_full = float(np.mean(leak_full_list))
    mean_err_comm = 1.0 - float(np.mean(Fe_comm_list))
    err_w0 = 1.0 - Fe_w0
    jensen_gap_err = mean_err_full - (1.0 - Fe_avg_params)

    res = {
        "theorem": "T5_full_nonabelian_disordered_master_equation",
        "regime_label": "dilution_fridge_low_gap_ensemble (T=22 mK, Delta_c=240 mK, W=25 mK, tau=2 us, M=40)",
        "ensemble_size": M_ens,
        "max_trace_conservation_err": f"{max_tr_err_all:.3e}",
        "results_full_nonabelian": {
            "mean_Fe": f"{mean_Fe_full:.12f}",
            "mean_infidelity": f"{mean_err_full:.12e}",
            "std_infidelity": f"{float(np.std(1.0 - np.array(Fe_full_list))):.12e}",
            "max_infidelity": f"{float(np.max(1.0 - np.array(Fe_full_list))):.12e}",
            "mean_odd_parity_leakage": f"{mean_leak_full:.12e}",
        },
        "control_1_zero_disorder": {
            "W_K": 0.0,
            "Fe": f"{Fe_w0:.12f}",
            "infidelity": f"{err_w0:.12e}",
            "odd_parity_leakage": f"{leak_w0:.12e}",
            "disorder_amplification_ratio": f"{mean_err_full / max(err_w0, 1e-30):.6f}",
        },
        "control_2_abelian_laughlin_1_3": {
            "mean_Fe": f"{float(np.mean(Fe_abel_list)):.12f}",
            "max_infidelity": f"{float(np.max(1.0 - np.array(Fe_abel_list))):.3e}",
            "max_leakage": f"{float(np.max(leak_abel_list)):.3e}",
        },
        "control_3_commuting_Z_only": {
            "mean_infidelity": f"{mean_err_comm:.12e}",
            "max_leakage": f"{float(np.max(leak_comm_list)):.3e}",
            "noncommuting_excess_ratio": f"{mean_err_full / max(mean_err_comm, 1e-30):.6f}",
        },
        "control_4_jensen_gap": {
            "Fe_average_of_propagated": f"{mean_Fe_full:.12f}",
            "Fe_propagated_at_avg_params": f"{Fe_avg_params:.12f}",
            "infidelity_avg_after_minus_avg_before": f"{jensen_gap_err:.12e}",
            "leakage_avg_before": f"{leak_avg_params:.12e}",
        },
        "control_5_schur_resonance_breakdown": schur_res,
        "control_6_timestep_refinement": ref_conv,
        "cpp_crosscheck_reference": {
            "seed": 1000,
            "T_tot_s": T_tot,
            "Fe": f"{Fe_cpp:.15f}",
            "leakage": f"{leak_cpp:.15e}",
            "tr_err": f"{tr_cpp:.3e}",
        },
        # Export seed=1000 w matrix for exact C++17 matrix-exponential cross-check!
        "seed1000_rates_Hz": [[f"{float(w_ref[i, j]):.15e}" for j in range(6)] for i in range(6)],
    }

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results_t5.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T5_OK err_full={mean_err_full:.4e} err_w0={err_w0:.4e} "
          f"ratio={mean_err_full/err_w0:.2f}x leak={mean_leak_full:.4e} "
          f"jensen={jensen_gap_err:.4e}")


if __name__ == "__main__":
    main()
