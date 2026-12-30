#!/usr/bin/env python3
"""Theorem 5: Full Non-Abelian Disordered Master-Equation Ensemble Benchmark
with Exact Geometric Flat-Connection Braid Operators (U_{j->i} = U_{i->j}^dag).

Constructs a 6-site 2D disordered variable-range hopping (VRH) graph around
four computational Ising sigma anyons sigma_1..sigma_4 at explicit 2D coordinates,
with straight vertical branch cuts extending downward (x = x_k, y < 0).

Every directed straight-line hop i -> j applies the exact ordered product of
6-anyon branch-cut crossing operators C_k^{s} = (gamma_5 gamma_k)^{s} restricted
to the exact 4D total-parity-conserving subspace (Pi_1234 * Pi_56 = +1), guaranteeing
exact reversal unitarity U_{j->i} = U_{i->j}^dag on all 30 directed edges and exact
zero error/leakage on every retraced edge or spanning-tree path!

Fixed to the canonical spanning-tree gauge G_s = U_{0->s} (parallel transport back
to the reservoir basepoint 0), every nontrivial closed loop retains its exact
gauge-invariant non-Abelian holonomy (Z_L, X_L, Y_L, or odd-winding psi-channel
parity-flipping leakage), and in-flight population p_in_flight is reported separately.

Includes 7 explicit controls:
  1. Retracing-hop controls: every single edge (0,j)<->(j,0) for j=1..5 AND full 5-edge tree give exact 0 error & 0 leakage
  2. Zero-disorder control (W = 0)
  3. Abelian Laughlin 1/3 control (scalar inverse phase e^{+/-i 2pi/3}, zero error & zero leakage)
  4. Commuting-only control (Z_L 4-cycle {0,1,2,3} only, zero odd-parity leakage)
  5. Jensen gap: <E_H[rho]>_H vs E_<H>[rho]
  6. Static Schur-complement resonance breakdown (neutral metal / puddle limit)
  7. Time-step refinement convergence (n_steps = 2, 4, 8, 16)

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


def make_6anyon_parity_even_sector() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Construct exact 4x4 matrices on the Pi_1234 * Pi_56 = +1 subspace of 6 Majoranas.
    Basis ordering:
      |0> = |00, 0> (Pi_12=+1, Pi_34=+1, Pi_56=+1 -> even qubit |0>_L, vacuum pair)
      |1> = |01, 1> (Pi_12=+1, Pi_34=-1, Pi_56=-1 -> odd leak, psi pair)
      |2> = |10, 1> (Pi_12=-1, Pi_34=+1, Pi_56=-1 -> odd leak, psi pair)
      |3> = |11, 0> (Pi_12=-1, Pi_34=-1, Pi_56=+1 -> even qubit |1>_L, vacuum pair)
    Returns (gammas_4, C_ops, B2_comp) where:
      - C_ops[k] = gamma_5 * gamma_{k+1} restricted to the 4D sector (C_k^dag = -C_k = C_k^{-1})
      - B2_comp  = exp(-pi/4 * gamma_2 * gamma_3) restricted to the 4D sector
    """
    I2 = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

    g1_4 = np.kron(X, I2)
    g2_4 = np.kron(Y, I2)
    g3_4 = np.kron(Z, X)
    g4_4 = np.kron(Z, Y)
    gammas_4 = [g1_4, g2_4, g3_4, g4_4]

    g6 = [np.kron(g, I2) for g in gammas_4]
    g6.append(np.kron(np.kron(Z, Z), X))  # gamma_5
    g6.append(np.kron(np.kron(Z, Z), Y))  # gamma_6

    # Check total parity Pi_1234 * Pi_56 = Z x Z x Z; +1 basis indices: 0(|000>), 3(|011>), 5(|101>), 6(|110>)
    Pi_tot = np.kron(np.kron(Z, Z), Z)
    idx = [0, 3, 5, 6]
    for i in idx:
        assert abs(Pi_tot[i, i] - 1.0) < 1e-15

    # Verify all C_k = gamma_5 * gamma_k preserve Pi_tot and restrict to unitary skew-Hermitian 4x4 matrices
    C_ops = []
    for k in range(4):
        Ck8 = g6[4] @ g6[k]
        assert np.linalg.norm(Ck8 @ Pi_tot - Pi_tot @ Ck8) < 1e-14
        Ck4 = Ck8[np.ix_(idx, idx)]
        assert np.linalg.norm(Ck4.conj().T @ Ck4 - np.eye(4)) < 1e-14
        assert np.linalg.norm(Ck4.conj().T + Ck4) < 1e-14  # C_k^dag = -C_k
        C_ops.append(Ck4)

    # Verify loop identities: C_2 C_1 = +i Z_L, C_3 C_2 = +i X_L, C_3 C_1 = -i Y_L on even subspace {0, 3}
    Z_L = -1j * (g1_4 @ g2_4)
    X_L = -1j * (g2_4 @ g3_4)
    Y_L = 1j * (g1_4 @ g3_4)
    assert np.linalg.norm((C_ops[1] @ C_ops[0])[np.ix_([0, 3], [0, 3])] - 1j * Z_L[np.ix_([0, 3], [0, 3])]) < 1e-14
    assert np.linalg.norm((C_ops[2] @ C_ops[1])[np.ix_([0, 3], [0, 3])] - 1j * X_L[np.ix_([0, 3], [0, 3])]) < 1e-14
    assert np.linalg.norm((C_ops[2] @ C_ops[0])[np.ix_([0, 3], [0, 3])] - (-1j * Y_L[np.ix_([0, 3], [0, 3])])) < 1e-14

    B2_8 = (np.eye(8, dtype=np.complex128) - g6[1] @ g6[2]) / np.sqrt(2.0)
    assert np.linalg.norm(B2_8 @ Pi_tot - Pi_tot @ B2_8) < 1e-14
    B2_4 = B2_8[np.ix_(idx, idx)]
    assert np.linalg.norm(B2_4.conj().T @ B2_4 - np.eye(4)) < 1e-14
    return gammas_4, C_ops, B2_4


def geometry_and_connection(C_ops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Explicit 2D coordinates (nm) for 4 computational anyons (vertical downward cuts)
    and 6 localized hopping sites. Computes exact ordered branch-cut crossing unitaries
    U_raw[i, j] with U_raw[j, i] == U_raw[i, j]^dag, and spanning-tree gauge-fixed
    unitaries U_gauge[i, j] = G_j^dag U_raw[i, j] G_i (G_s = U_raw[0, s]).
    """
    anyons = np.array([
        [35.0, 0.0],   # sigma_1
        [66.0, 0.0],   # sigma_2
        [95.0, 0.0],   # sigma_3
        [125.0, 0.0],  # sigma_4
    ], dtype=np.float64)

    coords = np.array([
        [0.0, 0.0],     # site 0: reservoir (pair origin)
        [48.0, -28.0],  # site 1: below, between sigma_1 & sigma_2
        [78.0, -28.0],  # site 2: below, between sigma_2 & sigma_3
        [82.0, 28.0],   # site 3: above, between sigma_2 & sigma_3
        [110.0, -28.0], # site 4: below, between sigma_3 & sigma_4
        [48.0, 28.0],   # site 5: above, between sigma_1 & sigma_2
    ], dtype=np.float64)

    I4 = np.eye(4, dtype=np.complex128)
    n_sites = len(coords)

    # Assert strict non-degeneracy: no segment hits any anyon directly
    def segment_crossings(p0: np.ndarray, p1: np.ndarray) -> list[tuple[float, int, int]]:
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        dx, dy = x1 - x0, y1 - y0
        hits: list[tuple[float, int, int]] = []
        for k in range(4):
            xk, yk = float(anyons[k, 0]), float(anyons[k, 1])
            assert abs(x0 - xk) > 1e-6 and abs(x1 - xk) > 1e-6, "Site on branch cut"
            if (x0 - xk) * (x1 - xk) < 0.0:
                t = (xk - x0) / dx
                assert 0.0 < t < 1.0
                y_hit = y0 + t * dy
                assert abs(y_hit - yk) > 0.5, f"Segment hits anyon {k+1} too closely: y={y_hit}"
                if y_hit < yk:
                    sgn = 1 if dx > 0.0 else -1
                    hits.append((t, k, sgn))
        hits.sort(key=lambda item: item[0])
        return hits

    U_raw = np.zeros((n_sites, n_sites, 4, 4), dtype=np.complex128)
    crossing_counts = np.zeros((n_sites, n_sites), dtype=int)
    for i in range(n_sites):
        for j in range(n_sites):
            U = I4.copy()
            if i != j:
                hits = segment_crossings(coords[i], coords[j])
                crossing_counts[i, j] = len(hits)
                for _, k, sgn in hits:
                    step_op = C_ops[k] if sgn == 1 else C_ops[k].conj().T
                    U = step_op @ U
            U_raw[i, j] = U

    # Verify exact unitarity and exact reversal inverse U_{j->i} == U_{i->j}^dag for ALL 30 edges!
    max_rev_err = 0.0
    for i in range(n_sites):
        for j in range(n_sites):
            err = float(np.linalg.norm(U_raw[j, i] - U_raw[i, j].conj().T))
            max_rev_err = max(max_rev_err, err)
            assert np.linalg.norm(U_raw[i, j].conj().T @ U_raw[i, j] - I4) < 1e-14
    assert max_rev_err < 1e-14, f"Reversal symmetry violated: {max_rev_err}"

    # Verify key physical loop holonomies (starting and ending at reservoir 0)
    def loop_op(seq: list[int]) -> np.ndarray:
        W = I4.copy()
        for a, b in zip(seq[:-1], seq[1:]):
            W = U_raw[a, b] @ W
        return W

    Z_even = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    X_even = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    W_Z = loop_op([0, 1, 2, 3, 0])        # encloses {sigma_1, sigma_2} -> +i Z_L
    W_X = loop_op([0, 5, 2, 4, 3, 0])     # encloses {sigma_2, sigma_3} -> +i X_L
    W_s1 = loop_op([0, 1, 5, 0])          # encloses {sigma_1} -> C_1 (odd leak!)
    W_s2 = loop_op([0, 5, 2, 3, 0])       # encloses {sigma_2} -> C_2 (odd leak!)
    W_s1_hom = loop_op([0, 1, 2, 5, 0])   # homotopic to {sigma_1} -> C_1!
    assert np.linalg.norm(W_Z[np.ix_([0, 3], [0, 3])] - 1j * Z_even) < 1e-14
    assert np.linalg.norm(W_X[np.ix_([0, 3], [0, 3])] - 1j * X_even) < 1e-14
    assert np.linalg.norm(W_s1 - C_ops[0]) < 1e-14
    assert np.linalg.norm(W_s2 - C_ops[1]) < 1e-14
    assert np.linalg.norm(W_s1_hom - C_ops[0]) < 1e-14
    assert np.linalg.norm(loop_op([0, 5, 0]) - I4) < 1e-14

    # Spanning-tree gauge fixing: G_s = U_raw[0, s]
    G = np.array([U_raw[0, s] for s in range(n_sites)], dtype=np.complex128)
    U_gauge = np.zeros_like(U_raw)
    for i in range(n_sites):
        for j in range(n_sites):
            U_gauge[i, j] = G[j].conj().T @ U_raw[i, j] @ G[i]
            assert np.linalg.norm(U_gauge[i, j].conj().T @ U_gauge[i, j] - I4) < 1e-14
    # Reversal inverse holds in gauge-fixed basis too, AND tree edges (0, s) are identically I_4!
    for i in range(n_sites):
        assert np.linalg.norm(U_gauge[0, i] - I4) < 1e-14
        assert np.linalg.norm(U_gauge[i, 0] - I4) < 1e-14
        for j in range(n_sites):
            assert np.linalg.norm(U_gauge[j, i] - U_gauge[i, j].conj().T) < 1e-14

    meta = {
        "anyons_nm": anyons.tolist(),
        "sites_nm": coords.tolist(),
        "branch_cut_convention": "vertical downward rays x = x_k, y < 0; +x crossing applies C_k = gamma_5 gamma_k, -x applies C_k^dag = -C_k",
        "max_reversal_unitarity_err": f"{max_rev_err:.3e}",
        "loop_checks": {
            "0-1-2-3-0": "Z_L (even vacuum return)",
            "0-5-2-4-3-0": "X_L (even vacuum return)",
            "0-1-5-0": "C_1 = gamma_5 gamma_1 (odd psi leakage)",
            "0-5-2-3-0": "C_2 = gamma_5 gamma_2 (odd psi leakage)",
            "0-1-2-5-0": "C_1 (topological invariance verified)",
            "0-5-0": "I (exact retracing identity)",
        },
        "crossing_counts": crossing_counts.tolist(),
    }
    return anyons, coords, U_raw, U_gauge, meta


def build_vrh_rates(seed: int, coords: np.ndarray, W_K: float, T_K: float,
                    Delta_c_K: float = 0.240, xi_c_nm: float = 60.0,
                    nu_Hz: float = 1e10) -> tuple[np.ndarray, np.ndarray]:
    """Full 2D VRH rate matrix w[src, dst] with correlated Gaussian disorder."""
    rng = np.random.default_rng(seed)
    Dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    l_corr = 60.0
    Kcov = np.exp(-0.5 * (Dmat[1:, 1:] / l_corr) ** 2) + 1e-12 * np.eye(5)
    Lcov = np.linalg.cholesky(Kcov)
    z = rng.standard_normal(5)
    E = np.zeros(6, dtype=np.float64)
    E[1:] = Delta_c_K + W_K * (Lcov @ z)

    w = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            d = Dmat[i, j]
            dE = E[j] - E[i]
            boltz = 1.0 if dE <= 0.0 else float(np.exp(-dE / T_K))
            w[i, j] = nu_Hz * float(np.exp(-2.0 * d / xi_c_nm)) * boltz
    return E, w


def build_abelian_connection(coords: np.ndarray, anyons: np.ndarray) -> np.ndarray:
    """Abelian Laughlin 1/3 flat connection: +x cut crossing multiplies by exp(+i 2pi/3) I_4,
    -x crossing multiplies by exp(-i 2pi/3) I_4 (exact inverse!)."""
    I4 = np.eye(4, dtype=np.complex128)
    U_ab = np.zeros((6, 6, 4, 4), dtype=np.complex128)
    phase_p = np.exp(1j * 2.0 * np.pi / 3.0)
    for i in range(6):
        for j in range(6):
            ph = 1.0 + 0.0j
            if i != j:
                x0, y0 = float(coords[i, 0]), float(coords[i, 1])
                x1, y1 = float(coords[j, 0]), float(coords[j, 1])
                dx, dy = x1 - x0, y1 - y0
                for k in range(4):
                    xk, yk = float(anyons[k, 0]), float(anyons[k, 1])
                    if (x0 - xk) * (x1 - xk) < 0.0:
                        t = (xk - x0) / dx
                        if y0 + t * dy < yk:
                            ph *= phase_p if dx > 0.0 else np.conj(phase_p)
            U_ab[i, j] = ph * I4
    return U_ab


def build_commuting_z_connection(coords: np.ndarray, anyons: np.ndarray, Z_L: np.ndarray) -> np.ndarray:
    """Like-for-like commuting Z_L flat connection on the FULL 30-directed-edge graph:
    every +x downward branch-cut crossing applies +i Z_L (and -x applies -i Z_L),
    guaranteeing exact reversal unitarity U_{j->i} == U_{i->j}^dag and zero odd-parity leakage
    while preserving the exact full graph, rates w, mid-interval braid B_2, and Hamiltonian H_m.
    """
    I4 = np.eye(4, dtype=np.complex128)
    Zp = 1j * Z_L
    Zm = -1j * Z_L
    U_z = np.zeros((6, 6, 4, 4), dtype=np.complex128)
    for i in range(6):
        for j in range(6):
            U = I4.copy()
            if i != j:
                x0, y0 = float(coords[i, 0]), float(coords[i, 1])
                x1, y1 = float(coords[j, 0]), float(coords[j, 1])
                dx, dy = x1 - x0, y1 - y0
                hits = []
                for k in range(4):
                    xk, yk = float(anyons[k, 0]), float(anyons[k, 1])
                    if (x0 - xk) * (x1 - xk) < 0.0:
                        t = (xk - x0) / dx
                        if y0 + t * dy < yk:
                            hits.append((t, 1 if dx > 0.0 else -1))
                hits.sort(key=lambda item: item[0])
                for _, sgn in hits:
                    U = (Zp if sgn == 1 else Zm) @ U
            U_z[i, j] = U
    # Verify exact reversal unitarity
    for i in range(6):
        for j in range(6):
            assert np.linalg.norm(U_z[j, i] - U_z[i, j].conj().T) < 1e-14
    # Spanning-tree gauge G_s = U_z[0, s] (same convention as U_gauge!)
    G = np.array([U_z[0, s] for s in range(6)], dtype=np.complex128)
    U_z_gauge = np.zeros_like(U_z)
    for i in range(6):
        for j in range(6):
            U_z_gauge[i, j] = G[j].conj().T @ U_z[i, j] @ G[i]
    for i in range(6):
        for j in range(6):
            assert np.linalg.norm(U_z_gauge[j, i] - U_z_gauge[i, j].conj().T) < 1e-14
    return U_z_gauge


def build_lindbladian(w: np.ndarray, U_edge: np.ndarray, H_comp: np.ndarray,
                      edge_mask: np.ndarray | None = None) -> np.ndarray:
    """Exact 96x96 Lindblad generator on vec(rho_0, ..., rho_5) (row-major)."""
    n_sites = 6
    d = 4
    d2 = d * d
    I4 = np.eye(d, dtype=np.complex128)
    L_H = -1j * (np.kron(H_comp, I4) - np.kron(I4, H_comp.T))
    M = np.zeros((n_sites * d2, n_sites * d2), dtype=np.complex128)
    for s in range(n_sites):
        M[s * d2:(s + 1) * d2, s * d2:(s + 1) * d2] += L_H
    for i in range(n_sites):
        for j in range(n_sites):
            if i == j:
                continue
            if edge_mask is not None and not edge_mask[i, j]:
                continue
            rate = w[i, j]
            if rate == 0.0:
                continue
            K = U_edge[i, j]
            KdK = K.conj().T @ K  # == I4
            M[j * d2:(j + 1) * d2, i * d2:(i + 1) * d2] += rate * np.kron(K, K.conj())
            M[i * d2:(i + 1) * d2, i * d2:(i + 1) * d2] -= 0.5 * rate * (
                np.kron(KdK, I4) + np.kron(I4, KdK.T)
            )
    return M


def run_channel(M: np.ndarray, T_tot: float, B_int: np.ndarray,
                n_steps: int = 4, mid_braid: bool = True) -> tuple[float, float, float, float]:
    """Propagate |Phi+> = (|0,0> + |3,3>)/sqrt(2) across the 96x96 generator.
    Returns (Fe, p_leak, p_in_flight, max_tr_err).
    """
    d = 4
    d2 = d * d
    n_sites = 6
    basis_q = [0, 3]
    S_step = expm(M * (T_tot / float(n_steps)))
    B_block = np.kron(B_int, B_int.conj())
    rho_ref_out = np.zeros((16, 16), dtype=np.complex128)
    max_tr_err = 0.0
    p_in_flight = 0.0
    for a in basis_q:
        for b in basis_q:
            v = np.zeros(n_sites * d2, dtype=np.complex128)
            rho0 = np.zeros((d, d), dtype=np.complex128)
            rho0[a, b] = 1.0
            v[:d2] = rho0.reshape(d2)
            for k in range(n_steps):
                v = S_step @ v
                if mid_braid and k == (n_steps // 2 - 1):
                    for s in range(n_sites):
                        v[s * d2:(s + 1) * d2] = B_block @ v[s * d2:(s + 1) * d2]
            rho_sum = np.zeros((d, d), dtype=np.complex128)
            for s in range(n_sites):
                block = v[s * d2:(s + 1) * d2].reshape((d, d))
                rho_sum += block
                if a == b and s >= 1:
                    p_in_flight += 0.5 * float(np.real(np.trace(block)))
            if mid_braid:
                rho_sum = B_int.conj().T @ rho_sum @ B_int
            exp_tr = 1.0 if a == b else 0.0
            max_tr_err = max(max_tr_err, abs(float(np.real(np.trace(rho_sum))) - exp_tr))
            rho_ref_out[a * 4:(a + 1) * 4, b * 4:(b + 1) * 4] = 0.5 * rho_sum
    phi = np.zeros(16, dtype=np.complex128)
    phi[0] = 1.0 / np.sqrt(2.0)
    phi[15] = 1.0 / np.sqrt(2.0)
    Fe = float(np.real(np.vdot(phi, rho_ref_out @ phi)))
    p_leak = 0.0
    for r_i in range(4):
        p_leak += float(np.real(rho_ref_out[r_i * 4 + 1, r_i * 4 + 1] + rho_ref_out[r_i * 4 + 2, r_i * 4 + 2]))
    return Fe, p_leak, p_in_flight, max_tr_err


def static_schur_resonance_test() -> dict:
    rows = []
    eps0 = 0.02
    t_c = 0.15
    tau_s = 10.0
    A_cc = np.array([[0.0, eps0], [-eps0, 0.0]])
    A_cb = t_c * np.eye(2)
    A_bc = -t_c * np.eye(2)
    for g_val in [5.0, 2.0, 1.0, 0.5, 0.2, 0.05]:
        A_bb = np.array([[0.0, g_val], [-g_val, 0.0]])
        A_full = np.block([[A_cc, A_cb], [A_bc, A_bb]])
        A_eff = A_cc - A_cb @ np.linalg.inv(A_bb) @ A_bc
        U_full_cc = expm(A_full * tau_s)[:2, :2]
        U_schur = expm(A_eff * tau_s)
        frob_err = float(np.linalg.norm(U_full_cc - U_schur, ord="fro"))
        e_est = eps0 + t_c ** 2 / max(g_val, 1e-6)
        rows.append({
            "bath_gap_g": g_val,
            "t_over_g": round(t_c / g_val, 6),
            "schur_U_frob_err": round(frob_err, 8),
            "schur_valid_regime": bool(g_val > e_est),
        })
    return {"eps0": eps0, "t_coupling": t_c, "tau": tau_s, "rows": rows}


def main() -> None:
    gammas_4, C_ops, B2 = make_6anyon_parity_even_sector()
    g1, g2, g3, _ = gammas_4
    anyons, coords, U_raw, U_gauge, geo_meta = geometry_and_connection(C_ops)
    U_ab = build_abelian_connection(coords, anyons)
    I4 = np.eye(4, dtype=np.complex128)
    Z_L = -1j * (g1 @ g2)
    X_L = -1j * (g2 @ g3)
    U_comm_full = build_commuting_z_connection(coords, anyons, Z_L)

    # Commuting-only mask: single 4-cycle 0-1-2-3-0 (encloses {sigma_1, sigma_2} -> Z_L only!)
    comm_mask = np.zeros((6, 6), dtype=bool)
    for a, b in [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0), (0, 3)]:
        comm_mask[a, b] = True

    # Verify Control 1: Retracing ANY single edge (0,j)<->(j,0) (incl. (0,5)!) and full 5-edge tree
    # gives EXACT zero infidelity and zero leakage (H=0, BOTH raw return and gauge-fixed)!
    _, w_rt = build_vrh_rates(seed=1000, coords=coords, W_K=0.025, T_K=0.022)
    retrace_checks = {}
    max_rt_err = 0.0
    max_rt_leak = 0.0
    for j in range(1, 6):
        mask = np.zeros((6, 6), dtype=bool)
        mask[0, j] = True
        mask[j, 0] = True
        M_g = build_lindbladian(w_rt, U_gauge, np.zeros((4, 4), dtype=np.complex128), edge_mask=mask)
        fe_g, lk_g, infl_g, te_g = run_channel(M_g, 2.0e-6, I4, n_steps=2, mid_braid=False)
        err_g = abs(1.0 - fe_g)
        max_rt_err = max(max_rt_err, err_g)
        max_rt_leak = max(max_rt_leak, abs(lk_g))
        # Also verify UNFIXED U_raw on the completed-return block rho_0 conditioned on return to 0!
        M_r = build_lindbladian(w_rt, U_raw, np.zeros((4, 4), dtype=np.complex128), edge_mask=mask)
        S_r = expm(M_r * 2.0e-6)
        v0 = np.zeros(6 * 16, dtype=np.complex128)
        rho0_in = np.zeros((4, 4), dtype=np.complex128)
        rho0_in[0, 0] = 0.5; rho0_in[3, 3] = 0.5
        v0[:16] = rho0_in.reshape(16)
        v_end = S_r @ v0
        rho0_end = v_end[:16].reshape((4, 4))
        lk_raw_site0 = float(np.real(rho0_end[1, 1] + rho0_end[2, 2]))
        assert lk_raw_site0 < 1e-13, f"Unfixed site-0 retracing leak on 0-{j}: {lk_raw_site0}"
        retrace_checks[f"edge_0_{j}"] = {
            "gauge_infidelity": f"{err_g:.3e}",
            "gauge_leakage": f"{lk_g:.3e}",
            "raw_site0_leakage": f"{lk_raw_site0:.3e}",
            "p_in_flight": f"{infl_g:.3e}",
        }
    # Full 5-edge star spanning tree: all (0, j) <-> (j, 0) simultaneously
    tree_mask = np.zeros((6, 6), dtype=bool)
    for j in range(1, 6):
        tree_mask[0, j] = True
        tree_mask[j, 0] = True
    M_tree = build_lindbladian(w_rt, U_gauge, np.zeros((4, 4), dtype=np.complex128), edge_mask=tree_mask)
    fe_tr, lk_tr, infl_tr, _ = run_channel(M_tree, 2.0e-6, I4, n_steps=2, mid_braid=False)
    retrace_checks["full_5edge_tree"] = {
        "gauge_infidelity": f"{abs(1.0 - fe_tr):.3e}",
        "gauge_leakage": f"{lk_tr:.3e}",
        "p_in_flight": f"{infl_tr:.3e}",
    }
    max_rt_err = max(max_rt_err, abs(1.0 - fe_tr))
    max_rt_leak = max(max_rt_leak, abs(lk_tr))
    assert max_rt_err < 1e-11 and max_rt_leak < 1e-12

    # Disordered ensemble benchmark (M = 40 realizations, T = 22 mK, Delta_c = 240 mK, W = 25 mK, tau = 2.0 us)
    T_K = 0.022
    Delta_c_K = 0.240
    W_K = 0.025
    T_tot = 2.0e-6
    M_ens = 40

    rng_h = np.random.default_rng(20261720)
    Fe_full_list, leak_full_list, infl_full_list = [], [], []
    Fe_comm_list, leak_comm_list = [], []
    Fe_w0_sameH_list, leak_w0_sameH_list, infl_w0_sameH_list = [], [], []
    Fe_abel_list, leak_abel_list = [], []
    max_tr_err_all = 0.0
    w_mean = np.zeros((6, 6), dtype=np.float64)
    H_mean = np.zeros((4, 4), dtype=np.complex128)

    # Precompute clean W=0 rate matrix ONCE for exact like-for-like zero-disorder comparison (same H_m, same B2!)
    _, w0 = build_vrh_rates(seed=0, coords=coords, W_K=0.0, T_K=T_K, Delta_c_K=Delta_c_K)

    for m in range(M_ens):
        _, w = build_vrh_rates(seed=1000 + m, coords=coords, W_K=W_K, T_K=T_K, Delta_c_K=Delta_c_K)
        w_mean += w / M_ens
        phi_z = float(rng_h.uniform(0.0, 2.0 * np.pi))
        phi_x = float(rng_h.uniform(0.0, 2.0 * np.pi))
        H_m = 0.5 * (2.0 * np.pi * 2.0e4) * (np.cos(phi_z) * Z_L + 0.5 * np.cos(phi_x) * X_L)
        H_mean += H_m / M_ens

        M_full = build_lindbladian(w, U_gauge, H_m)
        Fe_f, lk_f, inf_f, te_f = run_channel(M_full, T_tot, B2, n_steps=4, mid_braid=True)
        Fe_full_list.append(Fe_f)
        leak_full_list.append(lk_f)
        infl_full_list.append(inf_f)
        max_tr_err_all = max(max_tr_err_all, te_f)

        # Like-for-like zero-disorder control: W = 0, EXACT same H_m, B2, full 30-edge graph!
        M_w0_sameH = build_lindbladian(w0, U_gauge, H_m)
        Fe_w0h, lk_w0h, inf_w0h, te_w0h = run_channel(M_w0_sameH, T_tot, B2, n_steps=4, mid_braid=True)
        Fe_w0_sameH_list.append(Fe_w0h)
        leak_w0_sameH_list.append(lk_w0h)
        infl_w0_sameH_list.append(inf_w0h)
        max_tr_err_all = max(max_tr_err_all, te_w0h)

        # Like-for-like commuting control: FULL 30-edge graph, EXACT same w, H_m, B2, cut crossings +-i Z_L!
        M_comm = build_lindbladian(w, U_comm_full, H_m)
        Fe_c, lk_c, _, te_c = run_channel(M_comm, T_tot, B2, n_steps=4, mid_braid=True)
        Fe_comm_list.append(Fe_c)
        leak_comm_list.append(lk_c)
        max_tr_err_all = max(max_tr_err_all, te_c)

        M_abel = build_lindbladian(w, U_ab, np.zeros((4, 4), dtype=np.complex128))
        Fe_a, lk_a, _, te_a = run_channel(M_abel, T_tot, I4, n_steps=4, mid_braid=False)
        Fe_abel_list.append(Fe_a)
        leak_abel_list.append(lk_a)
        max_tr_err_all = max(max_tr_err_all, te_a)

    assert max_tr_err_all < 1e-10, f"Trace conservation failed: {max_tr_err_all}"
    assert max(abs(1.0 - x) for x in Fe_abel_list) < 1e-10
    assert max(leak_abel_list) < 1e-12
    assert max(leak_comm_list) < 1e-12

    # Jensen comparison: propagate at averaged (w_mean, H_mean) vs average after propagation
    M_avg_params = build_lindbladian(w_mean, U_gauge, H_mean)
    Fe_avg_params, leak_avg_params, _, _ = run_channel(M_avg_params, T_tot, B2, n_steps=4, mid_braid=True)

    # Separate clean W=0, H=0 baseline (NO ratio computed against disordered H_m run!)
    M_w0_h0 = build_lindbladian(w0, U_gauge, np.zeros((4, 4), dtype=np.complex128))
    Fe_w0_h0, leak_w0_h0, infl_w0_h0, _ = run_channel(M_w0_h0, T_tot, B2, n_steps=4, mid_braid=True)

    # Time-step refinement check on seed=1000
    _, w_ref = build_vrh_rates(seed=1000, coords=coords, W_K=W_K, T_K=T_K, Delta_c_K=Delta_c_K)
    H_ref = 0.5 * (2.0 * np.pi * 2.0e4) * (0.7 * Z_L + 0.4 * X_L)
    M_ref = build_lindbladian(w_ref, U_gauge, H_ref)
    ref_conv = {}
    for ns in [2, 4, 8, 16]:
        fe_ns, lk_ns, _, _ = run_channel(M_ref, T_tot, B2, n_steps=ns, mid_braid=True)
        ref_conv[f"n_steps_{ns}"] = {"Fe": round(fe_ns, 14), "leakage": round(lk_ns, 14)}
    assert abs(ref_conv["n_steps_16"]["Fe"] - ref_conv["n_steps_2"]["Fe"]) < 1e-10

    # Schur resonance breakdown test
    schur_res = static_schur_resonance_test()

    # Exact seed=1000 reference for C++17 independent RK4 cross-check (H=0, no mid-braid, gauge-fixed U_gauge!)
    M_cpp = build_lindbladian(w_ref, U_gauge, np.zeros((4, 4), dtype=np.complex128))
    Fe_cpp, leak_cpp, infl_cpp, tr_cpp = run_channel(M_cpp, T_tot, I4, n_steps=2, mid_braid=False)

    # Export integer-coded monomial map of U_gauge for C++17 (exact zero-dependency cross-check!)
    u_gauge_perm = []
    u_gauge_re = []
    u_gauge_im = []
    for i in range(6):
        pi_row, re_row, im_row = [], [], []
        for j in range(6):
            K = U_gauge[i, j]
            pr, rr, ir = [], [], []
            for r in range(4):
                hits = [c for c in range(4) if abs(K[r, c]) > 0.5]
                assert len(hits) == 1
                c0 = hits[0]
                pr.append(c0)
                rr.append(float(np.real(K[r, c0])))
                ir.append(float(np.imag(K[r, c0])))
            pi_row.append(pr); re_row.append(rr); im_row.append(ir)
        u_gauge_perm.append(pi_row); u_gauge_re.append(re_row); u_gauge_im.append(im_row)

    mean_Fe_full = float(np.mean(Fe_full_list))
    mean_err_full = 1.0 - mean_Fe_full
    mean_leak_full = float(np.mean(leak_full_list))
    mean_err_comm = 1.0 - float(np.mean(Fe_comm_list))
    mean_Fe_w0_sameH = float(np.mean(Fe_w0_sameH_list))
    mean_err_w0_sameH = 1.0 - mean_Fe_w0_sameH
    mean_leak_w0_sameH = float(np.mean(leak_w0_sameH_list))
    err_w0_h0 = 1.0 - Fe_w0_h0
    jensen_gap_err = mean_err_full - (1.0 - Fe_avg_params)

    res = {
        "theorem": "T5_full_nonabelian_disordered_master_equation",
        "connection_type": "exact_2d_flat_branch_cut_connection_spanning_tree_gauge (U_{j->i} = U_{i->j}^dag)",
        "geometry": geo_meta,
        "regime_label": "dilution_fridge_low_gap_ensemble (T=22 mK, Delta_c=240 mK, W=25 mK, tau=2 us, M=40)",
        "ensemble_size": M_ens,
        "max_trace_conservation_err": f"{max_tr_err_all:.3e}",
        "results_full_nonabelian": {
            "mean_Fe": f"{mean_Fe_full:.12f}",
            "mean_infidelity": f"{mean_err_full:.12e}",
            "std_infidelity": f"{float(np.std(1.0 - np.array(Fe_full_list))):.12e}",
            "max_infidelity": f"{float(np.max(1.0 - np.array(Fe_full_list))):.12e}",
            "mean_odd_parity_leakage": f"{mean_leak_full:.12e}",
            "mean_in_flight_prob": f"{float(np.mean(infl_full_list)):.12e}",
        },
        "control_0_retracing_paths": retrace_checks,
        "control_1_zero_disorder_same_H": {
            "W_K": 0.0,
            "matching": "exact same 40 random-phase H_m, B2, and full 30-edge graph",
            "mean_Fe": f"{mean_Fe_w0_sameH:.12f}",
            "mean_infidelity": f"{mean_err_w0_sameH:.12e}",
            "mean_odd_parity_leakage": f"{mean_leak_w0_sameH:.12e}",
            "mean_in_flight_prob": f"{float(np.mean(infl_w0_sameH_list)):.12e}",
            "disorder_amplification_ratio_same_H": f"{mean_err_full / max(mean_err_w0_sameH, 1e-30):.6f}",
        },
        "control_1b_clean_H0_baseline": {
            "W_K": 0.0,
            "H": "0",
            "Fe": f"{Fe_w0_h0:.12f}",
            "infidelity": f"{err_w0_h0:.12e}",
            "odd_parity_leakage": f"{leak_w0_h0:.12e}",
            "p_in_flight": f"{infl_w0_h0:.12e}",
        },
        "control_2_abelian_laughlin_1_3": {
            "mean_Fe": f"{float(np.mean(Fe_abel_list)):.12f}",
            "max_infidelity": f"{float(np.max(1.0 - np.array(Fe_abel_list))):.3e}",
            "max_leakage": f"{float(np.max(leak_abel_list)):.3e}",
        },
        "control_3_commuting_Z_only": {
            "matching": "full 30-edge graph, exact same w, H_m, and B2; every cut crossing replaced by +/-i Z_L (spanning-tree gauge)",
            "mean_infidelity": f"{mean_err_comm:.12e}",
            "max_leakage": f"{float(np.max(leak_comm_list)):.3e}",
            "noncommuting_excess_ratio_same_graph_H": f"{mean_err_full / max(mean_err_comm, 1e-30):.6f}",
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
            "p_in_flight": f"{infl_cpp:.15e}",
            "tr_err": f"{tr_cpp:.3e}",
        },
        "seed1000_rates_Hz": [[f"{float(w_ref[i, j]):.15e}" for j in range(6)] for i in range(6)],
        "u_gauge_perm": u_gauge_perm,
        "u_gauge_re": u_gauge_re,
        "u_gauge_im": u_gauge_im,
    }

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results_t5.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T5_OK rev_err={geo_meta['max_reversal_unitarity_err']} "
          f"rt_max_err={max_rt_err:.2e} rt_max_leak={max_rt_leak:.2e} "
          f"err_full={mean_err_full:.4e} err_w0_sameH={mean_err_w0_sameH:.4e} "
          f"ratio_W={mean_err_full/mean_err_w0_sameH:.2f}x "
          f"err_comm_full={mean_err_comm:.4e} ratio_nc={mean_err_full/mean_err_comm:.2f}x "
          f"leak={mean_leak_full:.4e} jensen={jensen_gap_err:.4e}")


if __name__ == "__main__":
    main()
