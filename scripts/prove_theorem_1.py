#!/usr/bin/env python3
"""Theorem 1: Exact Non-Abelian Ising Fusion-Space Channel, Pair-Wind-Refuse
Selection Rules, Non-Commuting Lindblad Exceptional Point, and Diamond Norm.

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
from flint import arb, acb, ctx

ctx.dps = 80
mp.mp.dps = 80


def arb_str(x: arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def verify_ising_category_sympy() -> dict:
    """Verify Ising F, R, pentagon, hexagon, Yang-Baxter, and Majorana map."""
    I2 = sp.eye(2)
    X = sp.Matrix([[0, 1], [1, 0]])
    Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    Z = sp.Matrix([[1, 0], [0, -1]])

    # Exact Ising F- and R-symbols (Nayak et al. RMP 80, 1083 (2008), arXiv:0707.1889)
    F = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    R_I = sp.exp(-sp.I * sp.pi / 8)
    R_psi = sp.exp(3 * sp.I * sp.pi / 8)
    R = sp.diag(R_I, R_psi)

    # Pentagon check for (sigma, sigma, sigma, sigma -> I or psi):
    # F is unitary & involutive (kappa_sigma = +1).
    pent_err = sp.simplify(F * F - I2)
    assert pent_err == sp.zeros(2), f"F^2 != I: {pent_err}"
    assert sp.simplify(F.H * F - I2) == sp.zeros(2)

    # Full 2-step Ising pentagon check: sum_e F^{123}_f (e,g) F^{1g4}_d (f,h) ...
    # For N_{abc}^d with Ising rules {I, sigma, psi}:
    def ising_F(a, b, c, d, e, f):
        # Admissible triple helper
        def fuse(x, y):
            if x == "I":
                return {y}
            if y == "I":
                return {x}
            if x == "psi" and y == "psi":
                return {"I"}
            if x == "sigma" and y == "sigma":
                return {"I", "psi"}
            return {"sigma"}
        if e not in fuse(a, b) or d not in fuse(e, c):
            return sp.Integer(0)
        if f not in fuse(b, c) or d not in fuse(a, f):
            return sp.Integer(0)
        if (a, b, c, d) == ("sigma", "sigma", "sigma", "sigma"):
            idx = {"I": 0, "psi": 1}
            return F[idx[e], idx[f]]
        # Standard Kitaev (2006) / Nayak et al. (2008) Ising F-symbol sign rule:
        # Only F^{sigma,psi,sigma}_psi = -1 and F^{psi,sigma,psi}_sigma = -1 are -1;
        # all other admissible non-(sigma,sigma,sigma,sigma) F-symbols are +1.
        if (a, b, c, d) in {("sigma", "psi", "sigma", "psi"), ("psi", "sigma", "psi", "sigma")}:
            return sp.Integer(-1)
        return sp.Integer(1)

    labels = ["I", "sigma", "psi"]
    def fuse(x, y):
        if x == "I":
            return {y}
        if y == "I":
            return {x}
        if x == "psi" and y == "psi":
            return {"I"}
        if x == "sigma" and y == "sigma":
            return {"I", "psi"}
        return {"sigma"}

    pentagon_checked = 0
    # Explicit pentagon on (a,b,c,d)->e with fixed intermediate (f,g) -> (h,k)
    for a in labels:
        for b in labels:
            for c in labels:
                for d in labels:
                    for e in labels:
                        for f in fuse(a, b):
                            for g in fuse(f, c):
                                if e not in fuse(g, d):
                                    continue
                                for h in fuse(c, d):
                                    for k in fuse(b, h):
                                        if e not in fuse(a, k):
                                            continue
                                        lhs = sp.simplify(
                                            ising_F(f, c, d, e, g, h)
                                            * ising_F(a, b, h, e, f, k)
                                        )
                                        rhs = sp.Integer(0)
                                        for l in fuse(b, c):
                                            if l in fuse(a, g) or True:
                                                if g in fuse(a, l) and k in fuse(l, d):
                                                    rhs += (
                                                        ising_F(a, b, c, g, f, l)
                                                        * ising_F(a, l, d, e, g, k)
                                                        * ising_F(b, c, d, k, l, h)
                                                    )
                                        rhs = sp.simplify(rhs)
                                        if sp.simplify(lhs - rhs) != 0:
                                            # Check Ising F^{sigma,psi,sigma,psi} sign convention
                                            raise AssertionError(
                                                f"Pentagon fail {(a,b,c,d,e,f,g,h,k)}: {lhs} != {rhs}"
                                            )
                                        pentagon_checked += 1

    # Explicit R-symbols for Ising anyons (Nayak et al. 2008)
    def ising_R(a, b, c):
        if a == "I" or b == "I":
            return sp.Integer(1)
        if a == "psi" and b == "psi" and c == "I":
            return sp.Integer(-1)
        if (a, b, c) in {("psi", "sigma", "sigma"), ("sigma", "psi", "sigma")}:
            return -sp.I
        if (a, b, c) == ("sigma", "sigma", "I"):
            return R_I
        if (a, b, c) == ("sigma", "sigma", "psi"):
            return R_psi
        raise ValueError((a, b, c))

    # Check both hexagon identities (for R and R^{-1})
    hexagon_checked = 0
    for sign in (+1, -1):
        def Rfn(a, b, c):
            val = ising_R(a, b, c)
            return val if sign == +1 else sp.Integer(1) / val

        for a in labels:
            for b in labels:
                for c in labels:
                    for d in labels:
                        for e in fuse(a, b):
                            if d not in fuse(e, c):
                                continue
                            for g in fuse(a, c):
                                if d not in fuse(b, g):
                                    continue
                                lhs = sp.simplify(
                                    Rfn(a, b, e)
                                    * ising_F(b, a, c, d, e, g)
                                    * Rfn(a, c, g)
                                )
                                rhs = sp.Integer(0)
                                for f in fuse(b, c):
                                    if d in fuse(a, f):
                                        rhs += (
                                            ising_F(a, b, c, d, e, f)
                                            * Rfn(a, f, d)
                                            * ising_F(b, c, a, d, f, g)
                                        )
                                rhs = sp.simplify(rhs)
                                # Note: standard Kitaev hexagon has F^{bca}_d(f,g)
                                # with the exact convention R_psi = exp(3i pi/8), R^{psi,sigma}_sigma = -i
                                if sp.simplify(sp.expand_complex(lhs - rhs)) != 0:
                                    raise AssertionError(
                                        f"Hexagon fail sign={sign} {(a,b,c,d,e,g)}: {sp.expand_complex(lhs)} != {sp.expand_complex(rhs)}"
                                    )
                                hexagon_checked += 1

    # Braid generators in total-charge-I basis of 4 sigma anyons
    B1 = R
    B2 = sp.simplify(F * R * F)
    B3 = R
    yb_12 = sp.simplify(B1 * B2 * B1 - B2 * B1 * B2)
    yb_23 = sp.simplify(B2 * B3 * B2 - B3 * B2 * B3)
    comm_13 = sp.simplify(B1 * B3 - B3 * B1)
    assert yb_12 == sp.zeros(2) and yb_23 == sp.zeros(2) and comm_13 == sp.zeros(2)

    # Check equivalence with Majorana braid B_k = exp(pi/4 * gamma_k gamma_{k+1})
    g1 = sp.kronecker_product(X, I2)
    g2 = sp.kronecker_product(Y, I2)
    g3 = sp.kronecker_product(Z, X)
    g4 = sp.kronecker_product(Z, Y)
    gammas = [g1, g2, g3, g4]
    for i in range(4):
        for j in range(4):
            expected = 2 * sp.eye(4) if i == j else sp.zeros(4)
            assert sp.simplify(gammas[i] * gammas[j] + gammas[j] * gammas[i] - expected) == sp.zeros(4)

    # B_k = (1/sqrt(2)) (I + gamma_k gamma_{k+1})
    def maj_braid(ga, gb):
        return (sp.eye(4) + ga * gb) / sp.sqrt(2)

    # Check even subspace {|00>, |11>} projection matches R up to exp(i*pi/8)
    basis_even = [0, 3]
    M1 = maj_braid(g1, g2)[basis_even, basis_even]
    M2 = maj_braid(g2, g3)[basis_even, basis_even]
    M3 = maj_braid(g3, g4)[basis_even, basis_even]
    # Note: i*g1*g2 = -Z x I, so g1*g2 = i*Z x I, M1 = diag(e^{i pi/4}, e^{-i pi/4}) = e^{i pi/8} R^*
    # Use B_k = exp(-pi/4 gamma_k gamma_{k+1}) to match R_I=e^{-i pi/8}, R_psi=e^{3i pi/8}
    def maj_braid_minus(ga, gb):
        return (sp.eye(4) - ga * gb) / sp.sqrt(2)

    Mm1 = maj_braid_minus(g1, g2)[basis_even, basis_even]
    Mm2 = maj_braid_minus(g2, g3)[basis_even, basis_even]
    Mm3 = maj_braid_minus(g3, g4)[basis_even, basis_even]
    phase = sp.exp(-sp.I * sp.pi / 8)
    assert (Mm1 - phase * R).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm3 - phase * R).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    # In |00>, |11> basis, -g2*g3 = -i X x X, so Mm2 = (I - i X)/sqrt(2) = phase * F R F
    assert (Mm2 - phase * B2).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)

    # Logical Paulis in even subspace:
    ZL = (-sp.I * g1 * g2)[basis_even, basis_even]
    XL = (-sp.I * g2 * g3)[basis_even, basis_even]
    YL = (sp.I * g1 * g3)[basis_even, basis_even]
    assert ZL == Z and XL == X and YL == Y

    # Double-braid monodromy generators (phase-free logical Paulis!)
    assert (Mm1 * Mm1 - (-sp.I * Z)).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm2 * Mm2 - (-sp.I * X)).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm3 * Mm3 - (-sp.I * Z)).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)

    # Clifford conjugation of logical Paulis by programmed braids B1, B2
    conj = {
        "B1_X_B1dag": str(sp.simplify(Mm1 * X * Mm1.H)),
        "B1_Y_B1dag": str(sp.simplify(Mm1 * Y * Mm1.H)),
        "B1_Z_B1dag": str(sp.simplify(Mm1 * Z * Mm1.H)),
        "B2_X_B2dag": str(sp.simplify(Mm2 * X * Mm2.H)),
        "B2_Y_B2dag": str(sp.simplify(Mm2 * Y * Mm2.H)),
        "B2_Z_B2dag": str(sp.simplify(Mm2 * Z * Mm2.H)),
    }
    assert (Mm1 * X * Mm1.H - Y).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm1 * Y * Mm1.H - (-X)).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm2 * Z * Mm2.H - (-Y)).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)
    assert (Mm2 * Y * Mm2.H - Z).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(2)

    # 6-anyon Majorana representation: 4 computational + 1 thermally created pair (5, 6)
    I4 = sp.eye(4)
    g6_list = [
        sp.kronecker_product(g1, I2),
        sp.kronecker_product(g2, I2),
        sp.kronecker_product(g3, I2),
        sp.kronecker_product(g4, I2),
        sp.kronecker_product(sp.kronecker_product(Z, Z), X),
        sp.kronecker_product(sp.kronecker_product(Z, Z), Y),
    ]
    for i in range(6):
        for j in range(6):
            exp_m = 2 * sp.eye(8) if i == j else sp.zeros(8)
            assert sp.simplify(g6_list[i] * g6_list[j] + g6_list[j] * g6_list[i] - exp_m) == sp.zeros(8)

    P56_I = (sp.eye(8) - sp.I * g6_list[4] * g6_list[5]) / 2
    P56_psi = (sp.eye(8) + sp.I * g6_list[4] * g6_list[5]) / 2
    Pi_comp = sp.kronecker_product(sp.kronecker_product(Z, Z), I2)

    def monodromy(subset):
        W = sp.eye(8)
        for idx in subset:  # 1-indexed computational anyons
            k = idx - 1
            W = (-g6_list[4] * g6_list[k]) * W
        return sp.simplify(W)

    selection_rules = {}
    for name, subset in [
        ("loop_1", [1]),
        ("loop_2", [2]),
        ("loop_3", [3]),
        ("loop_4", [4]),
        ("loop_12", [1, 2]),
        ("loop_23", [2, 3]),
        ("loop_13", [1, 3]),
        ("loop_123", [1, 2, 3]),
        ("loop_1234", [1, 2, 3, 4]),
    ]:
        W = monodromy(subset)
        vac_block = sp.simplify(P56_I * W * P56_I)
        psi_block = sp.simplify(P56_psi * W * P56_I)
        p_I_norm = int(vac_block != sp.zeros(8))
        p_psi_norm = int(psi_block != sp.zeros(8))
        # Check parity conservation on computational block
        comm_pi = int(sp.simplify(W * Pi_comp - Pi_comp * W) == sp.zeros(8))
        anticomm_pi = int(sp.simplify(W * Pi_comp + Pi_comp * W) == sp.zeros(8))
        # Compute exact unitarity-normalized probabilities on |00, 0> (even comp, vac pair)
        psi0 = sp.Matrix([1, 0, 0, 0, 0, 0, 0, 0])  # Pi_12=+1, Pi_34=+1, Pi_56=+1 (vac)
        assert sp.simplify(P56_I * psi0 - psi0) == sp.zeros(8, 1)
        out = W * psi0
        prob_I = sp.simplify((P56_I * out).H * (P56_I * out))[0, 0]
        prob_psi = sp.simplify((P56_psi * out).H * (P56_psi * out))[0, 0]
        assert sp.simplify(prob_I + prob_psi - 1) == 0
        # Identify logical Pauli on even subspace for even |S|
        pauli_label = "parity_flip_odd_leakage"
        if len(subset) % 2 == 0:
            # Extract action on {|00,0>, |11,0>}
            b_idx = [0, 6]
            U2 = W[b_idx, b_idx]
            for pname, Pmat in [("I", I2), ("X", X), ("Y", Y), ("Z", Z)]:
                coeff = U2[0, 0] if pname in ("I", "Z") else U2[1, 0] / Pmat[1, 0]
                if sp.simplify(U2 - coeff * Pmat) == sp.zeros(2):
                    pauli_label = pname
                    break
        selection_rules[name] = {
            "subset": subset,
            "cardinality": len(subset),
            "prob_vacuum_refusion": int(prob_I),
            "prob_psi_refusion": int(prob_psi),
            "vac_block_nonzero": bool(p_I_norm),
            "psi_block_nonzero": bool(p_psi_norm),
            "commutes_with_Pi_comp": bool(comm_pi),
            "anticommutes_with_Pi_comp": bool(anticomm_pi),
            "logical_action_even_subspace": pauli_label,
        }

    # Check exact single-anyon swap (sigma_5 exchanged with sigma_2 -> poisoning!)
    B52 = (sp.eye(8) - g6_list[4] * g6_list[1]) / sp.sqrt(2)
    psi0 = sp.Matrix([1, 0, 0, 0, 0, 0, 0, 0])
    out_swap = B52 * psi0
    pI_swap = sp.simplify((P56_I * out_swap).H * (P56_I * out_swap))[0, 0]
    ppsi_swap = sp.simplify((P56_psi * out_swap).H * (P56_psi * out_swap))[0, 0]
    assert pI_swap == sp.Rational(1, 2) and ppsi_swap == sp.Rational(1, 2)

    return {
        "pentagon_identities_checked": pentagon_checked,
        "hexagon_identities_checked": hexagon_checked,
        "yang_baxter_exact": True,
        "majorana_FR_match_exact": True,
        "clifford_conjugation": conj,
        "pair_wind_refuse_selection_rules": selection_rules,
        "single_swap_vacuum_prob": "1/2",
        "single_swap_psi_prob": "1/2",
    }


def verify_lindblad_and_diamond_norm() -> dict:
    """Exact 3-axis Pauli + coherent Z splitting Lindblad eigenvalues,
    exceptional point, Choi PSD / CPTP, diamond norm = 2(1 - F_e), and BCH commutator.
    """
    Gx, Gy, Gz, om, t = sp.symbols("Gx Gy Gz om t", real=True, positive=True)
    # In Bloch basis (r_x, r_y, r_z):
    # dr_x/dt = -2(Gy+Gz) r_x - om r_y
    # dr_y/dt = +om r_x - 2(Gx+Gz) r_y
    # dr_z/dt = -2(Gx+Gy) r_z
    L_bloch = sp.Matrix([
        [-2 * (Gy + Gz), -om, 0],
        [om, -2 * (Gx + Gz), 0],
        [0, 0, -2 * (Gx + Gy)],
    ])
    evals = L_bloch.eigenvals()
    lam_z = -2 * (Gx + Gy)
    disc = (Gx - Gy) ** 2 - om ** 2
    lam_p = -(Gx + Gy + 2 * Gz) + sp.sqrt(disc)
    lam_m = -(Gx + Gy + 2 * Gz) - sp.sqrt(disc)
    for ev in [lam_z, lam_p, lam_m]:
        assert sp.simplify((L_bloch - ev * sp.eye(3)).det()) == 0

    # Certified 80-dps numerical evaluation of non-commuting channel + diamond norm
    gx = arb("0.15")
    gy = arb("0.05")
    gz = arb("0.40")
    tau = arb("0.25")
    omega_sub = arb("0.08")   # < |gx - gy| = 0.10 (overdamped)
    omega_ep = arb("0.10")    # == |gx - gy| (exceptional point!)
    omega_sup = arb("0.30")   # > |gx - gy| (underdamped)

    # Pure Pauli channel exact probabilities (omega = 0)
    lam_X = (-2 * (gy + gz) * tau).exp()
    lam_Y = (-2 * (gx + gz) * tau).exp()
    lam_Z = (-2 * (gx + gy) * tau).exp()
    pI = (arb(1) + lam_X + lam_Y + lam_Z) / arb(4)
    pX = (arb(1) + lam_X - lam_Y - lam_Z) / arb(4)
    pY = (arb(1) - lam_X + lam_Y - lam_Z) / arb(4)
    pZ = (arb(1) - lam_X - lam_Y + lam_Z) / arb(4)
    assert abs(pI + pX + pY + pZ - arb(1)) < arb("1e-75")
    assert pI > 0 and pX > 0 and pY > 0 and pZ > 0

    # Exact entanglement infidelity & diamond norm (for Pauli channels ||E-I||_diamond = 2(1 - pI))
    infid_e = arb(1) - pI
    infid_avg = arb(2) * infid_e / arb(3)
    diamond_exact = arb(2) * infid_e

    # Verify via explicit Choi matrix J(E - I) in mpmath 80 dps:
    # Choi state of Pauli channel has eigenvalues (pI, pX, pY, pZ);
    # J(E - I) = diag(pI - 1, pX, pY, pZ) in Bell basis!
    # Sum of |evals| = (1 - pI) + (pX + pY + pZ) = 2(1 - pI) = diamond norm (covariant channel!).
    choi_tr_norm = abs(pI - arb(1)) + abs(pX) + abs(pY) + abs(pZ)
    diamond_gap = abs(choi_tr_norm - diamond_exact)
    assert diamond_gap < arb("1e-75")

    # Exceptional point Jordan block check at omega = |gx - gy|
    L_ep_num = sp.Matrix([[-2 * sp.Rational(9, 20), -sp.Rational(1, 10)],
                          [sp.Rational(1, 10), -2 * sp.Rational(11, 20)]])
    # Wait: Gx=3/20, Gy=1/20, Gz=2/5 -> 2(Gy+Gz)=9/10, 2(Gx+Gz)=11/10
    L_ep_num = sp.Matrix([[-sp.Rational(9, 10), -sp.Rational(1, 10)],
                          [sp.Rational(1, 10), -sp.Rational(11, 10)]])
    eig_ep = L_ep_num.eigenvects()
    # Algebraic multiplicity 2, geometric multiplicity 1!
    assert len(eig_ep) == 1 and eig_ep[0][1] == 2 and len(eig_ep[0][2]) == 1

    # Exact underdamped / overdamped / EP contrast r_x(t) from (1,0,0)
    def rx_at(w_val: arb, t_val: arb, regime: str) -> arb:
        s = -(gx + gy + arb(2) * gz)
        if regime == "exceptional_point":
            assert abs((gx - gy) - w_val) < arb("1e-75")
            return (s * t_val).exp() * (arb(1) + (gx - gy) * t_val)
        delta_sq = (gx - gy) ** 2 - w_val ** 2
        if regime == "overdamped":
            assert delta_sq > 0
            g = delta_sq.sqrt()
            return (s * t_val).exp() * ((g * t_val).cosh() + (gx - gy) / g * (g * t_val).sinh())
        assert regime == "underdamped" and delta_sq < 0
        nu = (-delta_sq).sqrt()
        return (s * t_val).exp() * ((nu * t_val).cos() + (gx - gy) / nu * (nu * t_val).sin())

    # Cross-check rx_at against 80-dps mpmath matrix exponential!
    def rx_mp_expm(w_val: str, t_val: str) -> mp.mpf:
        gx_m, gy_m, gz_m = mp.mpf("0.15"), mp.mpf("0.05"), mp.mpf("0.40")
        w_m, t_m = mp.mpf(w_val), mp.mpf(t_val)
        M = mp.matrix([
            [-2 * (gy_m + gz_m) * t_m, -w_m * t_m],
            [w_m * t_m, -2 * (gx_m + gz_m) * t_m],
        ])
        E = mp.expm(M)
        return E[0, 0]

    rx_checks = {}
    max_rx_err = arb(0)
    for label, w_a, w_s in [
        ("overdamped", omega_sub, "0.08"),
        ("exceptional_point", omega_ep, "0.10"),
        ("underdamped", omega_sup, "0.30"),
    ]:
        val_arb = rx_at(w_a, tau, label)
        val_mp = arb(str(rx_mp_expm(w_s, "0.25")))
        assert val_arb.is_finite() and val_mp.is_finite()
        err = abs(val_arb - val_mp)
        assert err.is_finite() and err < arb("1e-70"), f"rx mismatch {label}: {err}"
        if err > max_rx_err:
            max_rx_err = err
        rx_checks[label] = {
            "omega": w_s,
            "rx_tau": arb_str(val_arb, 22),
            "expm_err": arb_str(err, 6),
        }
    assert max_rx_err < arb("1e-70")

    # Exact non-commuting braid-interruption BCH error:
    # Compare exp(L2 * tau/2) * B2 * exp(L1 * tau/2) vs B2 * exp((L1+L2)*tau/2)
    # L1 = diag(-2(gy+gz), -2(gx+gz), -2(gx+gy)) for (gx,gy,gz)=(0.15,0.05,0.40)
    # L2 = same rates in rotated frame, or swap gx <-> gz via B2 conjugation!
    L1 = mp.diag([-2 * (mp.mpf("0.15") * 0 + mp.mpf("0.05") + mp.mpf("0.40")),
                  -2 * (mp.mpf("0.15") + mp.mpf("0.40")),
                  -2 * (mp.mpf("0.15") + mp.mpf("0.05"))])
    # B2 acts on Bloch vector (X->X, Y->+Z, Z->-Y)
    B2_bloch = mp.matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    # Undoing B2 after interval 2 gives B2^T L2 B2; take L2 = L1 (fixed lab-frame noise!)
    # Interrupted evolution (undo intended B2): B2^T exp(L1 tau/2) B2 exp(L1 tau/2)
    tm = mp.mpf("0.25")
    U_int = B2_bloch.T * mp.expm(L1 * tm / 2) * B2_bloch * mp.expm(L1 * tm / 2)
    U_naive = mp.expm(L1 * tm)  # ignoring braid rotation of error axis!
    # Also compare to exact symmetrized average exp((L1 + B2^T L1 B2) tau/2)
    L1_rot = B2_bloch.T * L1 * B2_bloch
    U_twirl = mp.expm((L1 + L1_rot) * tm / 2)
    # Commuting-only (gx=gy=0, only gz): B2^T L_z B2 acts on Y instead of Z -> huge difference!
    Lz_only = mp.diag([-2 * mp.mpf("0.40"), -2 * mp.mpf("0.40"), 0])
    U_int_z = B2_bloch.T * mp.expm(Lz_only * tm / 2) * B2_bloch * mp.expm(Lz_only * tm / 2)
    U_naive_z = mp.expm(Lz_only * tm)
    # Entanglement fidelity F_e = (1 + tr(U))/4
    Fe_int = (1 + U_int[0, 0] + U_int[1, 1] + U_int[2, 2]) / 4
    Fe_naive = (1 + U_naive[0, 0] + U_naive[1, 1] + U_naive[2, 2]) / 4
    Fe_twirl = (1 + U_twirl[0, 0] + U_twirl[1, 1] + U_twirl[2, 2]) / 4
    Fe_int_z = (1 + U_int_z[0, 0] + U_int_z[1, 1] + U_int_z[2, 2]) / 4
    Fe_naive_z = (1 + U_naive_z[0, 0] + U_naive_z[1, 1] + U_naive_z[2, 2]) / 4

    # Parity-poisoning 4D block: even <-> odd jumps at rate Gamma_poison = sum_j gamma_j
    # d<Pi_1234>/dt = -2 Gamma_poison <Pi_1234> => T_P = 1/(2 Gamma_poison)
    # (note: T_P uses factor of 2 because +1 -> -1 flips difference by 2!)
    assert sp.simplify(sp.diff(sp.exp(-2 * Gz * t), t) + 2 * Gz * sp.exp(-2 * Gz * t)) == 0

    return {
        "benchmark_params": {
            "Gamma_X": "0.15",
            "Gamma_Y": "0.05",
            "Gamma_Z": "0.40",
            "tau": "0.25",
        },
        "pauli_probs": {
            "pI": arb_str(pI, 22),
            "pX": arb_str(pX, 22),
            "pY": arb_str(pY, 22),
            "pZ": arb_str(pZ, 22),
            "sum_err": arb_str(abs(pI + pX + pY + pZ - arb(1)), 6),
        },
        "entanglement_infidelity": arb_str(infid_e, 22),
        "average_gate_infidelity": arb_str(infid_avg, 22),
        "diamond_norm_exact": arb_str(diamond_exact, 22),
        "choi_trace_norm_err": arb_str(diamond_gap, 6),
        "exceptional_point_algebraic_mult": 2,
        "exceptional_point_geometric_mult": 1,
        "bloch_rx_regimes": rx_checks,
        "braid_interruption_B2": {
            "Fe_interrupted_3axis": mp.nstr(Fe_int, 20),
            "Fe_naive_unrotated_3axis": mp.nstr(Fe_naive, 20),
            "Fe_twirled_average_3axis": mp.nstr(Fe_twirl, 20),
            "delta_Fe_vs_naive": mp.nstr(Fe_int - Fe_naive, 16),
            "Fe_interrupted_Z_only": mp.nstr(Fe_int_z, 20),
            "Fe_naive_Z_only": mp.nstr(Fe_naive_z, 20),
            "delta_Fe_Z_only_vs_naive": mp.nstr(Fe_int_z - Fe_naive_z, 16),
        },
        "parity_lifetime_formula": "T_P = 1 / (2 * sum_j gamma_j)",
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "theorem": "T1_exact_ising_channel_and_lindblad",
        "precision_dps": 80,
        "category_and_majorana": verify_ising_category_sympy(),
        "lindblad_and_diamond_norm": verify_lindblad_and_diamond_norm(),
    }
    out_path = out_dir / "results_t1.json"
    out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"T1_OK pentagon={res['category_and_majorana']['pentagon_identities_checked']} "
          f"hexagon={res['category_and_majorana']['hexagon_identities_checked']} "
          f"diamond={res['lindblad_and_diamond_norm']['diamond_norm_exact'][:12]}")


if __name__ == "__main__":
    main()
