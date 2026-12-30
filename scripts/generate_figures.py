#!/usr/bin/env python3
"""Generate 4 crisp publication-grade figures directly from verified JSON data.

Refuses python3 -O / PYTHONOPTIMIZE with exit code 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if not __debug__:
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_fig1_bulk_edge(t2: dict, out: Path) -> None:
    xs = np.logspace(-2, 1.5, 400)
    mod_j = (4.0 * xs ** 2 / (4.0 * xs ** 2 + 1.0)) ** 0.25
    arg_j_deg = -0.5 * np.degrees(np.arctan(1.0 / (2.0 * xs)))

    th = t2["finite_t_and_helstrom"]["thermal_linear_response_curve"]
    a_pts = np.array([float(r["alpha_lambdaE_over_kBT"]) for r in th])
    mod_th = np.array([float(r["mod_R_thermal"]) for r in th])
    arg_th_deg = np.degrees(np.array([float(r["arg_R_thermal_rad"]) for r in th]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    ax1.semilogx(xs, mod_j, lw=2.2, color="#1f4e79", label=r"$T=0$: $|J_{\mathrm{imp}}(x)| = [4x^2/(4x^2+1)]^{1/4}$")
    ax1.semilogx(a_pts, mod_th, "o--", ms=5.5, color="#c0392b", label=r"Linear-response thermal avg ($-\partial f/\partial \epsilon$)")
    ax1.axhline(1.0, ls=":", color="gray", lw=1.0)
    ax1.axvline(1.0 / (2.0 * np.sqrt(3.0)), ls="--", color="#27ae60", lw=1.2, label=r"$x_{1/2} = 1/(2\sqrt{3}) \approx 0.289$")
    ax1.set_ylabel("Visibility factor $|J_{\\mathrm{imp}}|$", fontsize=11)
    ax1.set_ylim(0, 1.08)
    ax1.set_title(r"Theorem 2: Bulk–Edge Coupling & Finite-$T$ Response (arXiv:0906.0310)", fontsize=10.8)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(True, which="both", alpha=0.25)

    ax2.semilogx(xs, arg_j_deg, lw=2.2, color="#1f4e79", label=r"$T=0$: $-\frac{1}{2}\arctan(1/2x)$ ($-45^\circ \to 0^\circ$)")
    ax2.semilogx(a_pts, arg_th_deg, "o--", ms=5.5, color="#c0392b", label="Thermal linear-response phase")
    ax2.axhline(-45.0, ls=":", color="#1f4e79", lw=1.0, label=r"Universal $\pi/4 = 45^\circ$ shift (p.2 & p.5 agree)")
    ax2.set_xlabel(r"Dimensionless bulk–edge coupling $x = \hbar\lambda^2 / (v_n E_{\mathrm{eff}})$", fontsize=11)
    ax2.set_ylabel("Phase shift (degrees)", fontsize=11)
    ax2.set_ylim(-54, 6)
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out, dpi=150, metadata={"CreationDate": None})
    plt.close(fig)


def make_fig2_sample_lifetimes(t3: dict, out: Path) -> None:
    samples = t3["real_sample_evaluations"]["gaas_52_samples"]
    temps = np.array([10.0, 15.0, 20.0, 30.0])
    colors = ["#1f4e79", "#2980b9", "#16a085", "#d35400", "#c0392b", "#7f8c8d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.9))
    for s, col in zip(samples, colors):
        th_act = [float(r["tau_hop_act_s"]) for r in s["temp_predictions"]]
        th_es23 = [float(r["tau_hop_ES_xi2p3lB_s"]) for r in s["temp_predictions"]]
        th_es60 = [float(r["tau_hop_ES_xi6p0lB_s"]) for r in s["temp_predictions"]]
        lbl = s["id"].replace("_via_Samkh", "").replace("_record", "")
        ax1.semilogy(temps, th_act, "o-", color=col, lw=1.8, label=f"{lbl} ($\\Delta$={float(s['Delta_52_meas_K'])*1e3:.0f} mK)")
        ax2.semilogy(temps, th_es23, "s--", color=col, lw=1.6, label=f"{lbl} ($T_{{\\mathrm{{ES}}}}$={float(s['T_ES_e4_xi2p3lB_K']):.2f} K)")
        ax2.fill_between(temps, th_es60, th_es23, color=col, alpha=0.09)

    for ax in (ax1, ax2):
        ax.set_xlabel("Temperature $T$ (mK)", fontsize=11)
        ax.set_ylabel(r"Single-hop timescale $\tau_{\mathrm{hop}}$ (s)", fontsize=11)
        ax.set_ylim(1e-11, 1e14)
        ax.grid(True, which="both", alpha=0.25)

    ax1.set_title("Arrhenius Single-Hop Scale ($\\Delta_{5/2}^{\\mathrm{meas}}$, $\\nu_0=\\Delta_n/h$)", fontsize=10.5)
    ax1.legend(loc="upper right", fontsize=7.5)
    ax2.set_title(r"ES-VRH Single-Hop Range ($\xi_c \in [2.3,\,6.0]\,\ell_B$, $e^*=e/4$)", fontsize=10.5)
    ax2.legend(loc="upper right", fontsize=7.5)
    fig.suptitle(r"Theorem 3: Illustrative Single-Hop Timescales (Not Device Parity Lifetimes; Omit $N_{\mathrm{qp}}, A$, Geometry)", fontsize=11.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, metadata={"CreationDate": None})
    plt.close(fig)


def make_fig3_pareto_braid(t4: dict, out: Path) -> None:
    rows = t4["optimal_braid_and_separation"]["pareto_table"]
    gammas = np.array([float(r["Gamma_Hz"]) for r in rows])
    eps_c0 = np.array([float(r["eps_min_C0"]) for r in rows])
    eps_c1 = np.array([float(r["eps_min_C1"]) for r in rows])
    eps_lz = np.array([float(r["eps_min_LZ"]) for r in rows])
    tau_c0 = np.array([float(r["tau_star_C0_ns"]) for r in rows])
    tau_c1 = np.array([float(r["tau_star_C1_ns"]) for r in rows])
    tau_lz = np.array([float(r["tau_star_LZ_ns"]) for r in rows])
    r_star = np.array([float(r["R_star_over_lB_at_10ns"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.7))
    ax1.loglog(gammas, eps_c0, "o-", lw=2.0, color="#c0392b", label=r"$C^0$ ramp ($\tau^{-2}$): $\frac{3}{2^{2/3}}(\hbar\Gamma/\Delta_n)^{2/3}$")
    ax1.loglog(gammas, eps_c1, "^-.", lw=2.0, color="#e67e22", label=r"$C^1$ ramp ($\tau^{-4}$): $\frac{5}{4^{4/5}}(\hbar\Gamma/\Delta_n)^{4/5}$")
    ax1.loglog(gammas, eps_lz, "s--", lw=2.0, color="#1f4e79", label=r"Analytic LZ: $\eta(1+\ln\eta^{-1})$, $c_{\mathrm{LZ}}=1$")
    ax1.axhline(1e-3, ls=":", color="gray", lw=1.1, label="FTQC threshold guide ($10^{-3}$)")
    ax1.set_ylim(2e-15, 4e-3)
    ax1.set_xlabel(r"Transport/poisoning rate $\Gamma$ ($\mathrm{s}^{-1}$)", fontsize=11)
    ax1.set_ylabel(r"Minimum achievable braid error $\epsilon_{\min}$", fontsize=11)
    ax1.set_title(r"Optimal Braid Error Floor ($B=6.72$ T, $\Delta_n=0.027\,E_C$)", fontsize=11)
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.grid(True, which="both", alpha=0.25)

    ax2.semilogx(gammas, r_star, "D-", lw=2.0, color="#16a085", label=r"$R^*/\ell_B$ at $\tau_b=10$ ns")
    ax2_r = ax2.twinx()
    ax2_r.loglog(gammas, tau_c0, "o--", lw=1.6, color="#c0392b", label=r"$\tau_b^*$ ($C^0$ ramp, ns)")
    ax2_r.loglog(gammas, tau_c1, "^-.", lw=1.6, color="#e67e22", label=r"$\tau_b^*$ ($C^1$ ramp, ns)")
    ax2_r.loglog(gammas, tau_lz, "v:", lw=1.6, color="#8e44ad", label=r"$\tau_b^*$ (LZ, ns)")
    ax2.set_xlabel(r"Transport/poisoning rate $\Gamma$ ($\mathrm{s}^{-1}$)", fontsize=11)
    ax2.set_ylabel(r"Optimal separation $R^*/\ell_B$", fontsize=11, color="#16a085")
    ax2_r.set_ylabel(r"Optimal braid time $\tau_b^*$ (ns)", fontsize=11, color="#c0392b")
    ax2.set_title(r"Optimal Separation $R^*$ & Braid Duration $\tau_b^*$", fontsize=11)
    ax2.grid(True, which="both", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)

    fig.suptitle(r"Theorem 4: Adiabatic vs. Transport Pareto Limits ($C^0, C^1$, LZ; arXiv:1601.05790)", fontsize=12.0)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, metadata={"CreationDate": None})
    plt.close(fig)


def make_fig4_t5_controls(t5: dict, out: Path) -> None:
    labels = [
        "Full\nNon-Abelian\n($W=25$ mK, $H_m$)",
        "Avg-Before\n(Jensen\nBias)",
        "Commuting\n$\\pm iZ_L$ (Full\nGraph, $H_m$)",
        "Zero-Disorder\n($W=0$,\nSame $H_m$)",
        "Abelian\n$\\nu=1/3$\nControl",
    ]
    vals = [
        float(t5["results_full_nonabelian"]["mean_infidelity"]),
        1.0 - float(t5["control_4_jensen_gap"]["Fe_propagated_at_avg_params"]),
        float(t5["control_3_commuting_Z_only"]["mean_infidelity"]),
        float(t5["control_1_zero_disorder_same_H"]["mean_infidelity"]),
        max(float(t5["control_2_abelian_laughlin_1_3"]["max_infidelity"]), 1e-16),
    ]
    cols = ["#c0392b", "#e67e22", "#2980b9", "#16a085", "#7f8c8d"]

    schur = t5["control_5_schur_resonance_breakdown"]["rows"]
    gs = np.array([float(r["t_over_g"]) for r in schur])
    errs = np.array([float(r["schur_U_frob_err"]) for r in schur])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.7))
    bars = ax1.bar(range(len(labels)), vals, color=cols, edgecolor="black", linewidth=0.7)
    ax1.set_yscale("log")
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Entanglement infidelity $1 - F_e$ (log scale)", fontsize=10.5)
    ax1.set_ylim(1e-16, max(vals) * 8.0)
    ax1.set_title(r"Full Non-Abelian vs. Controls ($T=22$ mK, $\tau=2\,\mu$s)", fontsize=11)
    ax1.grid(True, axis="y", which="both", alpha=0.25)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.4, f"{v:.1e}", ha="center", va="bottom", fontsize=7.5)

    ax2.loglog(gs, errs, "o-", lw=2.2, color="#8e44ad")
    ax2.axhline(0.1, ls="--", color="#c0392b", lw=1.1, label="10% propagator breakdown threshold")
    ax2.set_xlabel(r"Bath coupling ratio $t / g$ (resonant puddle $\to$ right)", fontsize=10.5)
    ax2.set_ylabel(r"Schur vs. full bath $\|U_{\mathrm{full},cc} - U_{\mathrm{Schur}}\|_F$", fontsize=10.5)
    ax2.set_title("Static Schur Elimination Breakdown Near Resonance", fontsize=11)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle("Theorem 5: 4-Anyon Non-Abelian VRH Master Equation & Negative Controls", fontsize=12.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = root / "data"
    figs = root / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    t2 = json.loads((data / "results_t2.json").read_text(encoding="utf-8"))
    t3 = json.loads((data / "results_t3.json").read_text(encoding="utf-8"))
    t4 = json.loads((data / "results_t4.json").read_text(encoding="utf-8"))
    t5 = json.loads((data / "results_t5.json").read_text(encoding="utf-8"))
    make_fig1_bulk_edge(t2, figs / "fig1_bulk_edge_coupling.png")
    make_fig2_sample_lifetimes(t3, figs / "fig2_sample_lifetimes.png")
    make_fig3_pareto_braid(t4, figs / "fig3_braid_pareto.png")
    make_fig4_t5_controls(t5, figs / "fig4_master_eq_controls.png")
    print("FIGURES_OK count=4")


if __name__ == "__main__":
    main()
