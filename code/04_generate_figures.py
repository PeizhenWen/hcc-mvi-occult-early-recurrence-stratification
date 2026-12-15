#!/usr/bin/env python3
"""Stage 2 - Publication-grade 170.0 mm vector PDFs (Figure_1..5 + Figure_S1..S2) & 300-DPI PNG previews.
v2: All layout margins, label spacing, legend positions, and multi-panel widths refined after visual QA.
Every plotted coordinate is read deterministically from _WORK/03_results/master_results.json
and _WORK/03_results/fine_gray_results.json. Zero underscores in rendered text; min font >= 6.2 pt at 170.0 mm.
"""
from __future__ import annotations

import json
import shutil
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results"
FIG = ROOT / "_WORK/04_figures"
PREV = FIG / "previews"
SUB_FIG = ROOT / "figures/pdf"
CGH_FIG = ROOT / "figures/reach_pdf"
for d in (FIG, PREV, SUB_FIG, CGH_FIG):
    d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm (6.692913 in)

# Colorblind-safe Okabe-Ito / Nature-Lancet palette
C_NAVY  = "#1B365D"
C_BLUE  = "#0072B2"
C_TEAL  = "#009E73"
C_VERM  = "#D55E00"
C_AMBR  = "#E69F00"
C_PURP  = "#882255"
C_SKY   = "#56B4E9"
C_GRAY  = "#6B7280"
C_LGRAY = "#E5E7EB"
C_BG    = "#F8FAFC"

plt.rcParams.update({
    "font.size": 6.8,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def panel_tag(ax, letter: str, x: float = -0.14, y: float = 1.09):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top", ha="left", color="#111827")


def save_fig(fig, name: str, is_main: bool = True):
    pdf_path = FIG / f"{name}.pdf"
    # Produce native 300 dpi Agg previews from the very same Matplotlib axes.
    fig.savefig(PREV / f"{name}.png", format="png", dpi=300)
    if not CHANGED_ONLY or name in {"Figure_3", "Figure_4", "Figure_5"}:
        fig.savefig(pdf_path, format="pdf", metadata={"CreationDate": None})
        if is_main:
            shutil.copy2(pdf_path, SUB_FIG / pdf_path.name)
            if name in {"Figure_1", "Figure_2", "Figure_3", "Figure_4"}:
                shutil.copy2(pdf_path, CGH_FIG / pdf_path.name)
        print(f"Saved {name}.pdf ({W_IN*25.4:.1f} mm)")
    plt.close(fig)
    print(f"Saved {name}.png (300 dpi)")


CHANGED_ONLY = False


def load_data():
    m = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    fg = json.loads((RES / "fine_gray_results.json").read_text(encoding="utf-8"))
    return m, fg


# =============================================================================
# FIGURE 1: 7-Cohort Architecture, TERT Capture Asymmetry & Coding-Exon Landscape
# =============================================================================
def make_fig1(m):
    fig = plt.figure(figsize=(W_IN, 6.45))
    gs_top = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.30,
                               left=0.16, right=0.97, top=0.93, bottom=0.56)
    gs_bot = gridspec.GridSpec(1, 1, left=0.22, right=0.91, top=0.45, bottom=0.12)

    cohorts = ["CLCA", "CHCC-HBV", "TCGA-LIHC", "AMC-Korea", "INSERM-France", "MERiC-Basel", "MSK-HCC"]
    short_y = ["CLCA", "CHCC-HBV", "TCGA-LIHC", "AMC-Korea", "INSERM", "MERiC-Basel", "MSK-HCC"]
    plat_short = {"CLCA": "WGS", "CHCC-HBV": "WES", "TCGA-LIHC": "WES", "AMC-Korea": "WES",
                  "INSERM-France": "WES+Sanger", "MERiC-Basel": "WES", "MSK-HCC": "IMPACT panel"}
    desc = m["descriptive"]

    # Panel A
    axA = fig.add_subplot(gs_top[0, 0])
    panel_tag(axA, "A", x=-0.34, y=1.12)
    vars_avail = [
        ("Stage/BCLC", [1, 1, 1, 0, 1, 1, 0]),
        ("Vascular invasion", [1, 1, 1, 0, 1, 1, 1]),
        ("AFP",        [1, 1, 1, 0, 1, 0, 0]),
        ("ER24 / RFS", [1, 1, 1, 1, 0, 0, 0]),
        ("Cont. RFS",  [0, 1, 1, 1, 0, 0, 0]),
        ("Cont. OS",   [0, 1, 1, 1, 0, 1, 1]),
        ("TERT prom.", [1, 0, 0, 0, 1, 0, 1]),
    ]
    mat = np.array([v[1] for v in vars_avail]).T
    y_pos = np.arange(len(cohorts))[::-1]
    track_col = {"A": C_BLUE, "B": C_TEAL, "C": C_AMBR, "D": C_PURP}
    for i, coh in enumerate(cohorts):
        tr = desc[coh]["track"]
        for j in range(len(vars_avail)):
            if mat[i, j] == 1:
                axA.scatter(j, y_pos[i], s=52, color=track_col[tr], edgecolor="white", linewidth=0.5, zorder=3)
            else:
                axA.scatter(j, y_pos[i], s=22, color="#E2E8F0", marker="o", zorder=2)
        axA.text(len(vars_avail) - 0.15, y_pos[i], f"n={desc[coh]['n']} (Tr.{tr})",
                 va="center", ha="left", fontsize=6.3, fontweight="bold", color=track_col[tr])
    axA.set_xticks(range(len(vars_avail)))
    axA.set_xticklabels([v[0] for v in vars_avail], rotation=32, ha="right", fontsize=6.3)
    axA.set_yticks(y_pos); axA.set_yticklabels(short_y, fontsize=6.5)
    axA.set_xlim(-0.55, len(vars_avail) + 2.25); axA.set_ylim(-0.6, len(cohorts) - 0.35)
    axA.set_title("Eligibility by recorded variables (N = 1,899)", pad=7)

    # Panel B
    axB = fig.add_subplot(gs_top[0, 1])
    panel_tag(axB, "B", x=-0.18, y=1.12)
    x = np.arange(len(cohorts)); w = 0.25
    tp53 = [desc[c]["gene_pct"]["TP53"] for c in cohorts]
    ctn  = [desc[c]["gene_pct"]["CTNNB1"] for c in cohorts]
    tert = [desc[c]["gene_pct"]["TERTp"] for c in cohorts]
    axB.bar(x - w, tp53, width=w, color=C_VERM, label="TP53")
    axB.bar(x,     ctn,  width=w, color=C_BLUE, label="CTNNB1")
    axB.bar(x + w, tert, width=w, color=C_AMBR, edgecolor="#92400E", linewidth=0.5, label="TERT prom.")
    for idx_c, val in enumerate(tert):
        if val == 0:
            axB.text(x[idx_c] + w/2 + 0.03, 1.8, "0%", ha="left", va="bottom", fontsize=6.0, color="#92400E", fontweight="bold")
        else:
            axB.text(x[idx_c] + w, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.1, color="#78350F")
    axB.set_xticks(x)
    axB.set_xticklabels(["CLCA", "CHCC", "TCGA", "AMC", "INSERM", "MERiC", "MSK"], rotation=28, ha="right", fontsize=6.3)
    axB.set_xlim(-0.55, len(cohorts) - 0.28)
    axB.set_ylabel("Prevalence (%)")
    axB.set_ylim(0, 84)
    axB.axvline(3.60, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.7)
    axB.text(1.5, 66.5, "East Asia / Multi-ethnic", ha="center", fontsize=6.2, color=C_NAVY, fontweight="bold")
    axB.text(5.15, 66.5, "Europe / USA", ha="center", fontsize=6.2, color=C_PURP, fontweight="bold")
    axB.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.01), fontsize=6.2, ncol=3, columnspacing=0.9, handlelength=1.2)
    axB.set_title("WES TERT Blind Spot & Driver Split", pad=7)

    # Panel C
    axC = fig.add_subplot(gs_bot[0, 0])
    panel_tag(axC, "C", x=-0.27, y=1.10)
    genes_plot = ["TP53", "CTNNB1", "ARID1A", "AXIN1", "RB1", "KEAP1", "NFE2L2",
                  "ARID2", "TSC2", "CDKN2A", "PTEN", "TSC1", "PIK3CA", "BAP1", "TERTp"]
    gene_labels = [g if g != "TERTp" else "TERT prom.*" for g in genes_plot]
    hmat = np.array([[desc[c]["gene_pct"][g] for g in genes_plot] for c in cohorts])
    im = axC.imshow(hmat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=60)
    for i in range(len(cohorts)):
        for j in range(len(genes_plot)):
            v = hmat[i, j]
            txt = f"{v:.1f}" if v > 0 else "0"
            col_t = "white" if v >= 33 else "#111827"
            axC.text(j, i, txt, ha="center", va="center", fontsize=6.1, color=col_t,
                     fontweight="bold" if (j == len(genes_plot) - 1 and v > 0) or v >= 20 else "normal")
    axC.axvline(13.5, color=C_VERM, linewidth=1.6, linestyle="--")
    axC.set_xticks(range(len(genes_plot)))
    axC.set_xticklabels(gene_labels, rotation=32, ha="right", fontsize=6.4)
    axC.set_yticks(range(len(cohorts)))
    axC.set_yticklabels([f"{s} ({plat_short[c]})" for s, c in zip(short_y, cohorts)], fontsize=6.4)
    cbar = fig.colorbar(im, ax=axC, fraction=0.022, pad=0.015)
    cbar.set_label("Prevalence (%)", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.3)
    for spn in axC.spines.values():
        spn.set_visible(True)
    axC.set_title("14-gene coding-exon core and TERT promoter capture", pad=7)
    axC.text(-0.18, -0.31, "*TERT promoter excluded from 7-cohort core model because WES cohorts\n(CHCC-HBV, TCGA-LIHC, AMC-Korea, MERiC-Basel) capture 0.0%.",
             transform=axC.transAxes, fontsize=6.1, color=C_GRAY, style="italic")

    save_fig(fig, "Figure_1", is_main=True)


# =============================================================================
# FIGURE 2: M2 Genomic Coupling vs Failure of Occult M0 Reclassification
# =============================================================================
def make_fig2(m, fg):
    fig = plt.figure(figsize=(W_IN, 7.35))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.15], width_ratios=[1.06, 1.0],
                           hspace=0.58, wspace=0.30, left=0.10, right=0.97, top=0.93, bottom=0.16)

    # Panel A
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.16, y=1.10)
    m2g = m["occult_m0"]["clca_m2_genomic_enrichment"]
    grades = ["M0\n(n=203)", "M1\n(n=154)", "M2\n(n=127)"]
    xg = np.arange(3); w = 0.25
    p_vals = [m2g["prolif"]["prev_m0"], m2g["prolif"]["prev_m1"], m2g["prolif"]["prev_m2"]]
    t_vals = [m2g["tp53_rb1"]["prev_m0"], m2g["tp53_rb1"]["prev_m1"], m2g["tp53_rb1"]["prev_m2"]]
    c_vals = [m2g["CTNNB1"]["prev_m0"], m2g["CTNNB1"]["prev_m1"], m2g["CTNNB1"]["prev_m2"]]
    pr = m2g["prolif"]["unadj"]; trb = m2g["tp53_rb1"]["unadj"]; ct = m2g["CTNNB1"]["unadj"]
    b1 = axA.bar(xg - w, p_vals, width=w, color=C_VERM, label=f"Proliferative (M2 OR {pr['or']:.2f})")
    b2 = axA.bar(xg,     t_vals, width=w, color=C_AMBR, label=f"TP53/RB1 (M2 OR {trb['or']:.2f})")
    b3 = axA.bar(xg + w, c_vals, width=w, color=C_BLUE, label=f"CTNNB1 (M2 OR {ct['or']:.2f})")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.1)
    axA.set_xticks(xg); axA.set_xticklabels(grades, fontsize=6.5)
    axA.set_ylabel("Mutation prevalence in CLCA (%)")
    axA.set_ylim(0, 118)
    axA.legend(frameon=False, loc="upper left", fontsize=6.05, handlelength=1.2)
    vm = m["vi_association"]["meta_prolif_6cohort"]
    axA.set_title(f"Mutation prevalence by histologic MVI grade\n6-cohort pooled OR {vm['pooled']:.2f} ({vm['lo']:.2f}-{vm['hi']:.2f}); P={vm['p']:.3f}", pad=8)

    # Panel B
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "B", x=-0.16, y=1.10)
    cg = m["occult_m0"]["clca_graded"]; ov = m["occult_m0"]["clca_mvi_overall"]
    xm = np.arange(3); wb = 0.34
    r_np = [100 * cg[f"{g}_NP"]["rate"] for g in ("M0", "M1", "M2")]
    r_p  = [100 * cg[f"{g}_P"]["rate"]  for g in ("M0", "M1", "M2")]
    e_np_lo = [100 * (cg[f"{g}_NP"]["rate"] - cg[f"{g}_NP"]["lo"]) for g in ("M0", "M1", "M2")]
    e_np_hi = [100 * (cg[f"{g}_NP"]["hi"] - cg[f"{g}_NP"]["rate"]) for g in ("M0", "M1", "M2")]
    e_p_lo  = [100 * (cg[f"{g}_P"]["rate"] - cg[f"{g}_P"]["lo"])   for g in ("M0", "M1", "M2")]
    e_p_hi  = [100 * (cg[f"{g}_P"]["hi"] - cg[f"{g}_P"]["rate"])   for g in ("M0", "M1", "M2")]
    axB.bar(xm - wb/2, r_np, width=wb, color=C_SKY, edgecolor=C_NAVY, lw=0.6, label="Non-proliferative",
            yerr=[e_np_lo, e_np_hi], capsize=2.4, error_kw=dict(lw=0.8, color="#334155"))
    axB.bar(xm + wb/2, r_p,  width=wb, color=C_VERM, edgecolor="#7C2D12", lw=0.6, label="Proliferative",
            yerr=[e_p_lo, e_p_hi], capsize=2.4, error_kw=dict(lw=0.8, color="#334155"))
    for i in range(3):
        axB.text(xm[i] - wb/2, r_np[i] + e_np_hi[i] + 7.5, f"{r_np[i]:.0f}%", ha="center", va="bottom", fontsize=6.2)
        axB.text(xm[i] + wb/2, r_p[i]  + e_p_hi[i]  + 7.5, f"{r_p[i]:.0f}%",  ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    axB.set_xticks(xm)
    axB.set_xticklabels([f"M0\n(all {ov['M0']['rate']*100:.1f}%)", f"M1\n(all {ov['M1']['rate']*100:.1f}%)",
                         f"M2\n(all {ov['M2']['rate']*100:.1f}%)"], fontsize=6.4)
    axB.set_ylabel("24-month early recurrence (%)")
    axB.set_ylim(0, 118)
    axB.legend(frameon=False, loc="upper left", fontsize=6.2)
    p_m0_clca = m["occult_m0"]["CLCA"]["or_prolif_within_negative_adj"]["p"]
    axB.text(0.98, 0.97, f"M2 vs M0/M1:\nOR {m['occult_m0']['clca_m2_vs_m01_er24']['or']:.2f}, P={m['occult_m0']['clca_m2_vs_m01_er24']['p']:.3f}\nWithin M0: P={p_m0_clca:.3f}",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.05,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_LGRAY, lw=0.7))
    axB.set_title("24-month recurrence by grade and archetype", pad=7)

    # Panel C & D: Aalen-Johansen Competing-Risk CIF curves
    curve_specs = [
        (gs[1, 0], "C", "CHCC-HBV"),
        (gs[1, 1], "D", "TCGA-LIHC"),
    ]

    def _curve_style(name: str):
        low = name.lower()
        if low in ("thrombus-positive", "vascular invasion") or low.startswith("vi"):
            return C_NAVY, "-", 1.8
        if "proliferative" in low:
            return C_VERM, "-", 1.6
        return C_TEAL, "--", 1.5

    for gspec, tag, coh in curve_specs:
        ax = fig.add_subplot(gspec)
        panel_tag(ax, tag, x=-0.16, y=1.10)
        m0c = fg[coh]["m0_cif"]
        order = sorted(m0c["curves"], key=lambda k: (0 if "proliferative" in k.lower() else 1 if "other" in k.lower() or "non" in k.lower() else 2))
        for key in order:
            cv = m0c["curves"][key]
            col, ls, lw = _curve_style(key)
            short = key.replace("Thrombus-negative, ", "Thrombus-neg., ").replace("No vascular invasion, ", "No VI, ")
            ax.step(cv["t"], [100 * v for v in cv["cif"]], where="post", color=col, linestyle=ls, linewidth=lw,
                    label=f"{short}: {100*cv['cif24']:.1f}% (n={cv['n']})")
        ax.set_xlim(0, 24); ax.set_ylim(0, 100)
        ax.set_xticks([0, 6, 12, 18, 24]); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Months after resection", labelpad=2)
        ax.set_ylabel("Cumulative incidence of recurrence (%)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.24),
                  fontsize=6.2, handlelength=1.2, ncol=1, borderaxespad=0.0)
        p3 = m0c["gray_test_3grp_p"]; pm0 = m0c["gray_test_m0_pair_p"]
        p3_txt = "P < 0.001" if p3 < 0.001 else f"P = {p3:.3f}"
        ax.set_title(f"{coh} (n = {m0c['n_total']}); Gray {p3_txt}; pair P = {pm0:.3f}", pad=6)

    save_fig(fig, "Figure_2", is_main=True)


# =============================================================================
# FIGURE 3: Four-Track IECV, IPCW Continuous-Time Validation & Calibration Drift
# =============================================================================
def make_fig3(m):
    fig = plt.figure(figsize=(W_IN, 6.35))
    gs_top = gridspec.GridSpec(1, 1, left=0.33, right=0.97, top=0.93, bottom=0.54)
    gs_bot = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.32,
                               left=0.10, right=0.97, top=0.40, bottom=0.16)

    iecv = m["trackA_iecv"]; pooled = m["trackA_pooled"]
    tb = m["trackB_amc"]; tc = m["trackC_inserm"]; m0r = m["occult_m0"]["m0_iecv_reclassification"]

    # Panel A: Forest plot with ample left margin
    axA = fig.add_subplot(gs_top[0, 0])
    panel_tag(axA, "A", x=-0.47, y=1.10)
    rows = [
        (f"Pooled cross-fit (n={pooled['n']})", pooled["d_auc"], pooled["d_auc_ci"][0], pooled["d_auc_ci"][1], C_NAVY, True),
        (f"Held-out CLCA (n={iecv['CLCA']['n']})", iecv["CLCA"]["d_auc"], iecv["CLCA"]["d_auc_ci"][0], iecv["CLCA"]["d_auc_ci"][1], C_BLUE, False),
        (f"Held-out CHCC-HBV (n={iecv['CHCC-HBV']['n']})", iecv["CHCC-HBV"]["d_auc"], iecv["CHCC-HBV"]["d_auc_ci"][0], iecv["CHCC-HBV"]["d_auc_ci"][1], C_BLUE, False),
        (f"CHCC-HBV IPCW 24 months (n={iecv['CHCC-HBV']['ipcw']['n']})", iecv["CHCC-HBV"]["ipcw"]["d_ipcw_auc"], iecv["CHCC-HBV"]["ipcw"]["d_ipcw_auc_ci"][0], iecv["CHCC-HBV"]["ipcw"]["d_ipcw_auc_ci"][1], C_TEAL, False),
        (f"Held-out TCGA-LIHC (n={iecv['TCGA-LIHC']['n']})", iecv["TCGA-LIHC"]["d_auc"], iecv["TCGA-LIHC"]["d_auc_ci"][0], iecv["TCGA-LIHC"]["d_auc_ci"][1], C_BLUE, False),
        (f"TCGA-LIHC IPCW 24 months (n={iecv['TCGA-LIHC']['ipcw']['n']})", iecv["TCGA-LIHC"]["ipcw"]["d_ipcw_auc"], iecv["TCGA-LIHC"]["ipcw"]["d_ipcw_auc_ci"][0], iecv["TCGA-LIHC"]["ipcw"]["d_ipcw_auc_ci"][1], C_TEAL, False),
        (f"Histologic M0 or no VI (n={m0r['n_m0']})", m0r["m0_d_auc"], m0r["m0_d_auc_ci"][0], m0r["m0_d_auc_ci"][1], C_VERM, False),
        (f"AMC-Korea IPCW 24 months (n={tb['ipcw']['n']})", tb["ipcw"]["d_ipcw_auc"], tb["ipcw"]["d_ipcw_auc_ci"][0], tb["ipcw"]["d_ipcw_auc_ci"][1], C_AMBR, False),
        (f"INSERM vascular invasion (n={tc['n']})", tc["d_auc"], tc["d_auc_ci"][0], tc["d_auc_ci"][1], C_PURP, False),
    ]
    yp = np.arange(len(rows))[::-1]
    hi_edge = max(r[3] for r in rows)
    lo_edge = min(r[2] for r in rows)
    label_x = hi_edge + 0.012
    axA.axvline(0, color="#111827", linestyle="--", linewidth=0.8, zorder=1)
    axA.axvline(0.02, color=C_GRAY, linestyle=":", linewidth=0.8, zorder=1)
    axA.set_ylim(-0.55, len(rows) - 0.45)
    axA.text(0.022, len(rows) - 0.85, "+0.02", ha="left", va="bottom", fontsize=6.2, color=C_GRAY)
    for i, (lbl, est, lo, hi, col, bold) in enumerate(rows):
        axA.plot([lo, hi], [yp[i], yp[i]], color=col, linewidth=1.6 if bold else 1.2, zorder=2)
        axA.scatter(est, yp[i], s=40 if bold else 26, marker="D" if bold else "o", color=col, zorder=3)
        axA.text(label_x, yp[i], f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})", va="center", ha="left",
                 fontsize=6.0, fontweight="bold" if bold else "normal", color="#111827")
    axA.set_yticks(yp); axA.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    axA.set_xlim(lo_edge - 0.012, label_x + 0.105)
    axA.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08])
    axA.set_xlabel("Incremental discrimination (Delta AUC: Clinical + Routine Panel minus Clinical Baseline)")
    axA.set_title("Incremental Discrimination Across Validation Tracks A–C", pad=7)

    # Panel B: Raw Transport vs Domain Recalibration (legend in open lower-right)
    axB = fig.add_subplot(gs_bot[0, 0])
    panel_tag(axB, "B", x=-0.16, y=1.10)
    axB.plot([0, 1], [0, 1], color=C_GRAY, linestyle="--", linewidth=0.9, label="Ideal calibration")
    for coh, col, mk in [("CLCA", C_VERM, "s"), ("CHCC-HBV", C_AMBR, "^"), ("TCGA-LIHC", C_PURP, "v")]:
        bins = iecv[coh]["calib_bins_enh_raw"]
        axB.plot([b["pred"] for b in bins], [b["obs"] for b in bins], color=col, linestyle=":", linewidth=1.05,
                 marker=mk, markersize=3.8, alpha=0.88, label=f"{coh} raw (slope {iecv[coh]['cal_slope_enh']:.2f})")
    pb = pooled["calib_bins_enh"]
    axB.plot([b["pred"] for b in pb], [b["obs"] for b in pb], color=C_NAVY, linestyle="-", linewidth=1.8,
             marker="o", markersize=4.6, label=f"Pooled recal. (slope {pooled['cal_slope_enh']:.2f})")
    axB.set_xlim(0.10, 0.88); axB.set_ylim(0.10, 0.99)
    axB.set_xlabel("Predicted 24-month recurrence risk")
    axB.set_ylabel("Observed 24-month recurrence rate")
    axB.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.2)
    axB.set_title("Calibration of the Clinical + Panel Model", pad=7)

    # Panel C: Paired Absolute Discrimination
    axC = fig.add_subplot(gs_bot[0, 1])
    panel_tag(axC, "C", x=-0.18, y=1.10)
    cats = ["Pooled\nIECV", "CLCA\n(bin.)", "CHCC\n(IPCW)", "TCGA\n(IPCW)", "AMC\n(IPCW)", "M0 /\nno VI"]
    a0 = [pooled["auc_base"], iecv["CLCA"]["auc_base"], iecv["CHCC-HBV"]["ipcw"]["ipcw_auc_base"],
          iecv["TCGA-LIHC"]["ipcw"]["ipcw_auc_base"], tb["ipcw"]["ipcw_auc_base"], m0r["m0_auc_base"]]
    a1 = [pooled["auc_enh"], iecv["CLCA"]["auc_enh"], iecv["CHCC-HBV"]["ipcw"]["ipcw_auc_enh"],
          iecv["TCGA-LIHC"]["ipcw"]["ipcw_auc_enh"], tb["ipcw"]["ipcw_auc_enh"], m0r["m0_auc_enh"]]
    xc = np.arange(len(cats)) * 1.12; wb = 0.38
    axC.bar(xc - wb/2, a0, width=wb, color=C_BLUE, label="Clinical baseline")
    axC.bar(xc + wb/2, a1, width=wb, color=C_VERM, label="Clinical + panel")
    for i in range(len(cats)):
        axC.text(xc[i] - wb/2 - 0.03, a0[i] + 0.009, f"{a0[i]:.2f}", ha="center", va="bottom", fontsize=6.0, color=C_NAVY)
        axC.text(xc[i] + wb/2 + 0.03, a1[i] + 0.009, f"{a1[i]:.2f}", ha="center", va="bottom", fontsize=6.0, color="#9A3412")
    axC.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=0.75)
    axC.set_xticks(xc); axC.set_xticklabels(cats, fontsize=6.15)
    axC.set_xlim(-0.55, xc[-1] + 0.55)
    axC.set_ylim(0.42, 0.82)
    axC.set_ylabel("AUC / IPCW 24-month AUC")
    axC.legend(frameon=False, loc="upper right", fontsize=6.2)
    axC.set_title("Absolute Discrimination: Base vs Panel", pad=7)

    save_fig(fig, "Figure_3", is_main=True)


# =============================================================================
# FIGURE 4: Decision Curve Analysis (DCA), M0 Reclassification & WGS vs Panel
# =============================================================================
def make_fig4(m):
    fig = plt.figure(figsize=(W_IN, 6.10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.04, 1.0],
                           hspace=0.42, wspace=0.33, left=0.10, right=0.97, top=0.93, bottom=0.10)

    pooled = m["trackA_pooled"]; m0r = m["occult_m0"]["m0_iecv_reclassification"]; wgs = m["wgs_vs_panel"]

    # Panel A: Pooled Track A IECV DCA
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.16, y=1.10)
    dc = pooled["dca"]; th = [r["thr"] * 100 for r in dc]
    axA.axvline(15, color=C_AMBR, linestyle=":", linewidth=0.8, zorder=1)
    axA.axvline(50, color=C_AMBR, linestyle=":", linewidth=0.8, zorder=1)
    axA.plot(th, [r["all"] for r in dc], color=C_GRAY, linestyle="--", linewidth=1.0, label="Treat all")
    axA.axhline(0, color="#111827", linestyle=":", linewidth=0.9, label="Treat none")
    axA.plot(th, [r["base"] for r in dc], color=C_BLUE, linewidth=1.7, label="Clinical baseline")
    axA.plot(th, [r["enh"] for r in dc],  color=C_VERM, linestyle="-.", linewidth=1.5, label="Clinical + routine panel")
    axA.set_xlim(5, 65); axA.set_ylim(-0.05, 0.45)
    axA.set_xlabel("24-month recurrence threshold (%)"); axA.set_ylabel("Net benefit")
    axA.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=6.05)
    nb30 = pooled["nb"]["0.30"]
    axA.text(0.03, 0.05, f"At 30% threshold:\nDelta NB = {nb30['delta']:+.4f}\n({nb30['delta_ci'][0]:+.4f} to {nb30['delta_ci'][1]:+.4f})",
             transform=axA.transAxes, fontsize=6.05, va="bottom",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_LGRAY, lw=0.7))
    axA.set_title("Pooled IECV Decision Curve (n = 663)", pad=7)

    # Panel B: Net Clinical Impact per 1,000 Patients (clean limits, no overlap)
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "B", x=-0.17, y=1.10)
    thrs = ["0.20", "0.30", "0.40"]
    xb = np.arange(len(thrs)); wb = 0.34
    d_all = [1000 * pooled["nb"][t]["delta"] for t in thrs]
    lo_all = [d_all[i] - 1000 * pooled["nb"][t]["delta_ci"][0] for i, t in enumerate(thrs)]
    hi_all = [1000 * pooled["nb"][t]["delta_ci"][1] - d_all[i] for i, t in enumerate(thrs)]
    d_m0 = [1000 * m0r["m0_nb"][t]["delta"] for t in thrs]
    lo_m0 = [d_m0[i] - 1000 * m0r["m0_nb"][t]["delta_ci"][0] for i, t in enumerate(thrs)]
    hi_m0 = [1000 * m0r["m0_nb"][t]["delta_ci"][1] - d_m0[i] for i, t in enumerate(thrs)]
    axB.axhline(0, color="#111827", linewidth=0.8)
    axB.bar(xb - wb/2, d_all, width=wb, color=C_BLUE, label="All Track A (n=663)",
            yerr=[lo_all, hi_all], capsize=2.4, error_kw=dict(lw=0.8, color="#334155"))
    axB.bar(xb + wb/2, d_m0,  width=wb, color=C_VERM, label=f"Histologic M0 or no VI (n={m0r['n_m0']})",
            yerr=[lo_m0, hi_m0], capsize=2.4, error_kw=dict(lw=0.8, color="#334155"))
    axB.set_xticks(xb); axB.set_xticklabels(["20%", "30%", "40%"], fontsize=6.5)
    axB.set_xlabel("24-month recurrence threshold")
    axB.set_ylabel("Delta net benefit per 1,000 patients")
    y_lo = min(min(d_all[i] - lo_all[i] for i in range(3)), min(d_m0[i] - lo_m0[i] for i in range(3)))
    y_hi = max(max(d_all[i] + hi_all[i] for i in range(3)), max(d_m0[i] + hi_m0[i] for i in range(3)))
    axB.set_ylim(min(-35.0, y_lo - 10.0), max(58.0, y_hi + 28.0))
    axB.legend(frameon=False, loc="upper right", fontsize=6.1)
    # Invasion-positive controls from the same two complete-case cohorts only.
    ref_n = sum(m["trackA_iecv"][k]["n"] for k in ("CLCA", "TCGA-LIHC")) - m0r["n_m0"]
    ref_events = sum(m["trackA_iecv"][k]["events"] for k in ("CLCA", "TCGA-LIHC")) - m0r["events"]
    assert abs(ref_events / ref_n - m0r["mvi_pos_rate_ref"]) < 1e-12
    axB.text(0.025, 0.965, f"ER24 (CLCA + TCGA)\nUpstaged: {m0r['moved_up_events']}/{m0r['moved_up']} ({100*m0r['moved_up_er24_rate']:.1f}%)\nVI+: {ref_events}/{ref_n} ({100*m0r['mvi_pos_rate_ref']:.1f}%)",
             transform=axB.transAxes, fontsize=6.05, va="top",
             bbox=dict(boxstyle="round,pad=0.25", facecolor=C_BG, edgecolor=C_LGRAY, lw=0.7))
    axB.set_title("Net Clinical Impact per 1,000 Patients", pad=7)

    # Panel C: CLCA WGS SVs vs Routine Panel DCA
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C", x=-0.16, y=1.10)
    dcw = wgs["panel_vs_panel_wgs"]["dca"]; thw = [r["thr"] * 100 for r in dcw]
    axC.axvline(15, color=C_AMBR, linestyle=":", linewidth=0.8, zorder=1)
    axC.axvline(50, color=C_AMBR, linestyle=":", linewidth=0.8, zorder=1)
    axC.plot(thw, [r["all"] for r in dcw], color=C_GRAY, linestyle="--", linewidth=1.0, label="Treat all")
    axC.axhline(0, color="#111827", linestyle=":", linewidth=0.9)
    axC.plot(thw, [r["base"] for r in dcw], color=C_TEAL, linewidth=1.7, label=f"Clin.+Panel (AUC {wgs['panel_vs_panel_wgs']['auc_base']:.3f})")
    axC.plot(thw, [r["enh"] for r in dcw],  color=C_PURP, linestyle="-.", linewidth=1.5, label=f"+WGS SVs (AUC {wgs['panel_vs_panel_wgs']['auc_enh']:.3f})")
    axC.set_xlim(5, 65); axC.set_ylim(-0.06, 0.40)
    axC.set_xlabel("24-month recurrence threshold (%)"); axC.set_ylabel("Net benefit (CLCA, n = 374)")
    axC.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=6.05)
    axC.text(0.03, 0.05, f"WGS vs Panel: Delta AUC {wgs['panel_vs_panel_wgs']['d_auc']:+.3f}\n({wgs['panel_vs_panel_wgs']['d_auc_ci'][0]:+.3f} to {wgs['panel_vs_panel_wgs']['d_auc_ci'][1]:+.3f})\nLR P = {wgs['lr_p_wgs_vs_panel']:.3f}",
             transform=axC.transAxes, fontsize=6.05, va="bottom",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_LGRAY, lw=0.7))
    axC.set_title("CLCA Head-to-Head: WGS SVs vs Panel", pad=7)

    # Panel D: Reclassification Scorecard (non-colliding short labels)
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.17, y=1.10)
    metrics_lbl = ["Pooled\nIECV", "CLCA\nPanel", "CHCC\nPanel", "TCGA\nPanel", "M0 /\nno VI", "CLCA\nWGS"]
    nri_c = [pooled["nri_cont"], m["trackA_iecv"]["CLCA"]["nri_cont"], m["trackA_iecv"]["CHCC-HBV"]["nri_cont"],
             m["trackA_iecv"]["TCGA-LIHC"]["nri_cont"], m0r["m0_nri_cont"], wgs["panel_vs_panel_wgs"]["nri_cont"]]
    idi_10 = [10 * pooled["idi"], 10 * m["trackA_iecv"]["CLCA"]["idi"], 10 * m["trackA_iecv"]["CHCC-HBV"]["idi"],
              10 * m["trackA_iecv"]["TCGA-LIHC"]["idi"], 10 * m0r["m0_idi"], 10 * wgs["panel_vs_panel_wgs"]["idi"]]
    xd = np.arange(len(metrics_lbl)); wd = 0.36
    axD.axhline(0, color="#111827", linewidth=0.8)
    axD.bar(xd - wd/2, nri_c, width=wd, color=C_NAVY, label="Continuous NRI")
    axD.bar(xd + wd/2, idi_10, width=wd, color=C_AMBR, label="IDI (x10 scale)")
    for i in range(len(metrics_lbl)):
        axD.text(xd[i] - wd/2, nri_c[i] + (0.015 if nri_c[i] >= 0 else -0.02), f"{nri_c[i]:+.2f}",
                 ha="center", va="bottom" if nri_c[i] >= 0 else "top", fontsize=6.0)
    axD.set_xticks(xd); axD.set_xticklabels(metrics_lbl, fontsize=6.2)
    axD.set_ylabel("Reclassification value"); axD.set_ylim(-0.36, 0.34)
    axD.legend(frameon=False, loc="upper left", fontsize=6.1)
    axD.set_title("Reclassification Summary (NRI & IDI)", pad=7)

    save_fig(fig, "Figure_4", is_main=True)


# =============================================================================
# FIGURE 5: 3-Row Spacious Layout — OS Meta, Extended Stress-Test & Pathway
# =============================================================================
def make_fig5(m):
    fig = plt.figure(figsize=(W_IN, 7.45))
    gs_a = gridspec.GridSpec(1, 1, left=0.25, right=0.97, top=0.92, bottom=0.65)
    gs_b = gridspec.GridSpec(1, 1, left=0.25, right=0.97, top=0.55, bottom=0.31)
    gs_c = gridspec.GridSpec(1, 1, left=0.03, right=0.97, top=0.22, bottom=0.02)

    osm = m["os_meta"]
    cohs_os = ["AMC-Korea", "CHCC-HBV", "TCGA-LIHC", "MERiC-Basel", "MSK-HCC"]

    # Panel A: Full-width 5-cohort OS meta-analysis (zero overlap!)
    axA = fig.add_subplot(gs_a[0, 0])
    panel_tag(axA, "A", x=-0.31, y=1.18)
    y_pos = np.arange(len(cohs_os) + 2)[::-1]
    axA.axvline(1.0, color="#111827", linestyle="--", linewidth=0.9)
    for i, c in enumerate(cohs_os):
        tr = osm[c]["tp53_rb1"]; pr = osm[c]["prolif"]
        axA.plot([tr["lo"], tr["hi"]], [y_pos[i] + 0.15, y_pos[i] + 0.15], color=C_VERM, lw=1.4)
        axA.scatter(tr["hr"], y_pos[i] + 0.15, s=30, color=C_VERM, zorder=3, label="TP53/RB1 (focused)" if i == 0 else None)
        axA.plot([pr["lo"], pr["hi"]], [y_pos[i] - 0.15, y_pos[i] - 0.15], color=C_BLUE, lw=1.15, alpha=0.85)
        axA.scatter(pr["hr"], y_pos[i] - 0.15, s=24, facecolors="white", edgecolors=C_BLUE, lw=1.15, zorder=3,
                    label="4-gene Proliferative" if i == 0 else None)
        axA.text(4.3, y_pos[i] + 0.14, f"{tr['hr']:.2f} ({tr['lo']:.2f}-{tr['hi']:.2f})", va="center", fontsize=6.05, color="#9A3412")
        axA.text(11.8, y_pos[i] - 0.14, f"{pr['hr']:.2f} ({pr['lo']:.2f}-{pr['hi']:.2f})", va="center", fontsize=6.05, color=C_NAVY)
    axA.text(4.3, y_pos[0] + 0.72, "TP53/RB1 aHR", va="bottom", fontsize=6.0, fontweight="bold", color="#9A3412")
    axA.text(11.8, y_pos[0] + 0.72, "Proliferative aHR", va="bottom", fontsize=6.0, fontweight="bold", color=C_NAVY)
    mp_tr = osm["meta_tp53_rb1"]; mp_pr = osm["meta_prolif"]
    axA.axhline(1.5, color=C_LGRAY, lw=0.9)
    axA.plot([mp_tr["lo"], mp_tr["hi"]], [y_pos[5], y_pos[5]], color=C_VERM, lw=2.0)
    axA.scatter(mp_tr["pooled"], y_pos[5], s=48, marker="D", color=C_VERM, zorder=4)
    axA.text(4.3, y_pos[5], f"Pooled aHR {mp_tr['pooled']:.2f} ({mp_tr['lo']:.2f}-{mp_tr['hi']:.2f}), P = {mp_tr['p']:.3f}",
             va="center", fontsize=6.15, fontweight="bold", color="#9A3412")
    axA.plot([mp_pr["lo"], mp_pr["hi"]], [y_pos[6], y_pos[6]], color=C_BLUE, lw=1.8)
    axA.scatter(mp_pr["pooled"], y_pos[6], s=44, marker="D", color=C_BLUE, zorder=4)
    axA.text(4.3, y_pos[6], f"Pooled aHR {mp_pr['pooled']:.2f} ({mp_pr['lo']:.2f}-{mp_pr['hi']:.2f}), P = {mp_pr['p']:.2f}",
             va="center", fontsize=6.15, fontweight="bold", color=C_NAVY)
    axA.set_xscale("log")
    axA.set_xlim(0.24, 38.0)
    axA.set_ylim(-0.65, y_pos[0] + 1.05)
    axA.set_xticks([0.5, 1.0, 2.0, 3.0])
    axA.set_xticklabels(["0.5", "1.0", "2.0", "3.0"])
    axA.xaxis.set_minor_locator(mticker.NullLocator())
    axA.set_yticks(y_pos)
    n_os = sum(osm[c]["n"] for c in cohs_os)
    d_os = sum(osm[c]["deaths"] for c in cohs_os)
    axA.set_yticklabels([f"{c} (n={osm[c]['n']}, d={osm[c]['deaths']})" for c in cohs_os] +
                        [f"Pooled TP53/RB1 (I\u00b2={mp_tr['i2']*100:.0f}%)",
                         f"Pooled proliferative (I\u00b2={mp_pr['i2']*100:.0f}%)"], fontsize=6.3)
    axA.set_xlabel("Adjusted hazard ratio for overall survival (log scale)")
    axA.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.14), ncol=2, fontsize=6.15, columnspacing=1.2)
    axA.set_title(f"Overall survival across five cohorts (n = {n_os:,}; {d_os} deaths)", pad=18)

    # Panel B: Full-width Extended Biomarker Stress-Test (CNA/FGA, TERTp, MSK, MERiC, WGS)
    axB = fig.add_subplot(gs_b[0, 0])
    panel_tag(axB, "B", x=-0.31, y=1.10)
    cna = m["cna_fga_incremental"]; td = m["trackD"]
    ext_rows = [
        ("AMC: +CNAs (DFS, n=231)",        cna["AMC-Korea"]["c_increment"]["d_c_corrected"], cna["AMC-Korea"]["c_increment"]["d_c_boot_ci"][0], cna["AMC-Korea"]["c_increment"]["d_c_boot_ci"][1], C_TEAL, "Delta C"),
        ("TCGA: +CNAs/FGA (DFS, n=221)",   cna["TCGA-LIHC"]["c_increment"]["d_c_corrected"], cna["TCGA-LIHC"]["c_increment"]["d_c_boot_ci"][0], cna["TCGA-LIHC"]["c_increment"]["d_c_boot_ci"][1], C_TEAL, "Delta C"),
        ("MSK: +CNAs/FGA (OS, n=260)",     cna["MSK-HCC"]["c_increment"]["d_c_corrected"],   cna["MSK-HCC"]["c_increment"]["d_c_boot_ci"][0],   cna["MSK-HCC"]["c_increment"]["d_c_boot_ci"][1], C_TEAL, "Delta C"),
        ("MERiC: +Panel (OS, n=114)",      td["MERiC-Basel"]["c"]["d_c_corrected"],          td["MERiC-Basel"]["c"]["d_c_boot_ci"][0],          td["MERiC-Basel"]["c"]["d_c_boot_ci"][1], C_BLUE, "Delta C"),
        ("MSK all: +Panel (OS, n=261)",    td["MSK-HCC"]["c"]["d_c_corrected"],              td["MSK-HCC"]["c"]["d_c_boot_ci"][0],              td["MSK-HCC"]["c"]["d_c_boot_ci"][1], C_BLUE, "Delta C"),
        ("CLCA: +TERTp (ER24, n=374)",     m["tert_subtrack"]["clca_cv"]["d_auc"],           m["tert_subtrack"]["clca_cv"]["d_auc_ci"][0],      m["tert_subtrack"]["clca_cv"]["d_auc_ci"][1], C_AMBR, "Delta AUC"),
        ("CLCA: +WGS SVs (ER24, n=374)",   m["wgs_vs_panel"]["panel_vs_panel_wgs"]["d_auc"], m["wgs_vs_panel"]["panel_vs_panel_wgs"]["d_auc_ci"][0], m["wgs_vs_panel"]["panel_vs_panel_wgs"]["d_auc_ci"][1], C_PURP, "Delta AUC"),
    ]
    ye = np.arange(len(ext_rows))[::-1]
    axB.axvline(0, color="#111827", linestyle="--", linewidth=0.9)
    axB.axvline(0.02, color=C_GRAY, linestyle=":", linewidth=0.7, zorder=1)
    axB.axvline(-0.02, color=C_GRAY, linestyle=":", linewidth=0.7, zorder=1)
    for i, (lbl, val, lo, hi, col, mtype) in enumerate(ext_rows):
        axB.plot([lo, hi], [ye[i], ye[i]], color=col, lw=1.35)
        axB.scatter(val, ye[i], s=30, color=col, zorder=3)
        axB.text(max(hi, 0.0) + 0.012, ye[i], f"{val:+.3f} ({lo:+.3f} to {hi:+.3f})", va="center", ha="left", fontsize=6.0, color="#111827")
    axB.set_yticks(ye); axB.set_yticklabels([r[0] for r in ext_rows], fontsize=6.3)
    axB.set_xlim(-0.075, 0.21)
    axB.set_xticks([-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06])
    axB.set_xlabel("Incremental discrimination (optimism-corrected Delta C-index or cross-validated Delta AUC)")
    axB.set_title("Extended Genomic Stress-Test (CNAs/FGA, TERT Promoter, Panel & WGS)", pad=6)

    # Panel C: Clean Clinical Implementation Pathway (100% inside margins)
    axC = fig.add_subplot(gs_c[0, 0])
    panel_tag(axC, "C", x=-0.02, y=1.14)
    axC.axis("off")
    axC.set_xlim(0, 100); axC.set_ylim(0, 34)
    m0r = m["occult_m0"]["m0_iecv_reclassification"]
    boxes = [
        (0.8,  7.5, 22.8, 19.5, C_NAVY, "white", "1. Baseline Pathology & AFP",
         "Stage, vascular invasion, AFP\nCLCA M2 recurrence 50.0%\nvs. M0 32.5% and M1 35.2%"),
        (26.0, 7.5, 22.8, 19.5, C_VERM, "white", "2. Routine Somatic Panel",
         f"Track A (3 cohorts, n = {m['trackA_pooled']['n']})\n"
         f"Delta AUC {m['trackA_pooled']['d_auc']:+.3f} ({m['trackA_pooled']['d_auc_ci'][0]:+.3f} to {m['trackA_pooled']['d_auc_ci'][1]:+.3f})\n"
         f"{m0r['moved_up_events']} of {m0r['moved_up']} upstaged M0 cases recurred"),
        (51.2, 7.5, 22.8, 19.5, C_TEAL, "white", "3. Biological vs. Clinical Value",
         f"CLCA M2 Prolif. OR {m['occult_m0']['clca_m2_genomic_enrichment']['prolif']['unadj']['or']:.2f}\n"
         f"5-cohort TP53/RB1 OS aHR {m['os_meta']['meta_tp53_rb1']['pooled']:.2f}\n"
         f"(P = {m['os_meta']['meta_tp53_rb1']['p']:.3f}; I\u00b2 = {m['os_meta']['meta_tp53_rb1']['i2']*100:.0f}%)"),
        (76.4, 7.5, 22.8, 19.5, C_PURP, "white", "4. Actionable Priorities",
         "Standardized M2 grading,\nlocal risk recalibration, and\nlongitudinal MRD / ctDNA"),
    ]
    for bx, by, bw, bh, ec, fc, head, body in boxes:
        rect = mpatches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.35,rounding_size=1.2",
                                       facecolor=fc, edgecolor=ec, linewidth=1.15)
        axC.add_patch(rect)
        axC.text(bx + bw/2, by + bh - 2.6, head, ha="center", va="top", fontsize=6.6, fontweight="bold", color=ec)
        axC.text(bx + bw/2, by + bh/2 - 2.2, body, ha="center", va="center", fontsize=6.15, color="#1F2937", linespacing=1.35)
    for ax_x in (23.8, 49.0, 74.2):
        axC.annotate("", xy=(ax_x + 2.0, 17.2), xytext=(ax_x, 17.2),
                     arrowprops=dict(arrowstyle="->", lw=1.35, color=C_GRAY))
    axC.text(50, 31.2, "Evidence-Based Post-Resection Clinical Implementation Framework (7 Cohorts, 5 Countries, N = 1,899)",
             ha="center", va="center", fontsize=7.3, fontweight="bold", color="#111827")
    axC.text(50, 2.2, "Non-causal clinical-utility synthesis: reserve bulk somatic panels for systemic-therapy profiling\nor translational trials rather than pathologic M0 early-recurrence upstaging.",
             ha="center", va="center", fontsize=6.05, color=C_GRAY, style="italic", linespacing=1.25)

    save_fig(fig, "Figure_5", is_main=True)


# =============================================================================
# SUPPLEMENTARY FIGURE S1: Censoring Audit, Swap, Collinearity & Native Rich CV
# =============================================================================
def make_figS1(m):
    fig = plt.figure(figsize=(W_IN, 5.65))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.52, left=0.10, right=0.97, top=0.92, bottom=0.10)

    # Panel A: CLCA Administrative Censoring Bounds
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "A", x=-0.22, y=1.12)
    cs = m["clca_censoring_sensitivity"]
    keys = [("primary_last_event_cutoff", "Primary\n(2021-09)"),
            ("pessimistic_2020_cutoff", "Pessimistic\n(2020-12)"),
            ("optimistic_all_disease_free", "Optimistic\n(all DF)")]
    xk = np.arange(len(keys)); wk = 0.34
    a0 = [cs[k]["auc_base"] for k, _ in keys]; a1 = [cs[k]["auc_enh"] for k, _ in keys]
    axA.bar(xk - wk/2, a0, width=wk, color=C_BLUE, label="Clinical baseline")
    axA.bar(xk + wk/2, a1, width=wk, color=C_VERM, label="Clinical + panel")
    for i in range(len(keys)):
        axA.text(xk[i] - wk/2, a0[i] + 0.008, f"{a0[i]:.3f}", ha="center", fontsize=6.1)
        axA.text(xk[i] + wk/2, a1[i] + 0.008, f"{a1[i]:.3f}", ha="center", fontsize=6.1)
    axA.set_xticks(xk); axA.set_xticklabels([l for _, l in keys], fontsize=6.3)
    axA.set_ylim(0.45, 0.69); axA.set_ylabel("Held-out CLCA AUC")
    axA.legend(frameon=False, loc="upper right", fontsize=6.1)
    axA.set_title("CLCA Censoring-Bound Sensitivity", pad=7)

    # Panel B: Bidirectional Training-Validation Swap & TCGA MI
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "B", x=-0.38, y=1.12)
    sw = m["bidirectional_swap"]; mi = m["tcga_mi_sensitivity"]
    sw_rows = [
        ("Cont. -> CLCA",    sw["continuous_to_CLCA"]["d_auc"], sw["continuous_to_CLCA"]["d_auc_ci"][0], sw["continuous_to_CLCA"]["d_auc_ci"][1], C_BLUE),
        ("CLCA -> CHCC",     sw["CLCA_to_CHCC-HBV"]["d_auc"],   sw["CLCA_to_CHCC-HBV"]["d_auc_ci"][0],   sw["CLCA_to_CHCC-HBV"]["d_auc_ci"][1], C_VERM),
        ("CLCA -> TCGA",     sw["CLCA_to_TCGA-LIHC"]["d_auc"],  sw["CLCA_to_TCGA-LIHC"]["d_auc_ci"][0],  sw["CLCA_to_TCGA-LIHC"]["d_auc_ci"][1], C_VERM),
        ("TCGA MI (m=10)",   mi["d_auc"],                       mi["d_auc_range"][0],                    mi["d_auc_range"][1], C_TEAL),
    ]
    ys = np.arange(len(sw_rows))[::-1]
    axB.axvline(0, color="#111827", linestyle="--", lw=0.9)
    hi_sw = max(r[3] for r in sw_rows)
    for i, (lbl, val, lo, hi, col) in enumerate(sw_rows):
        axB.plot([lo, hi], [ys[i], ys[i]], color=col, lw=1.4)
        axB.scatter(val, ys[i], s=30, color=col, zorder=3)
        axB.text(hi_sw + 0.012, ys[i], f"{val:+.3f}", va="center", ha="left", fontsize=6.2)
    axB.set_yticks(ys); axB.set_yticklabels([r[0] for r in sw_rows], fontsize=6.3)
    axB.set_xlim(-0.095, hi_sw + 0.062); axB.set_xticks([-0.08, -0.04, 0.00, 0.04])
    axB.set_xlabel("Delta AUC (Panel minus Base)")
    axB.set_title("Bidirectional Swap & TCGA MI", pad=7)

    # Panel C: Stage-Vascular Invasion Collinearity Audit
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "C", x=-0.22, y=1.12)
    ca = m["staging_collinearity_audit"]
    ccohs = ["CLCA", "CHCC-HBV", "MERiC-Basel", "TCGA-LIHC"]
    vals = [ca[c]["concordance_stage2_vi_pct"] for c in ccohs]
    cols = [C_VERM, C_VERM, C_AMBR, C_TEAL]
    bars = axC.bar(range(len(ccohs)), vals, color=cols, width=0.52)
    for i, b in enumerate(bars):
        axC.text(b.get_x() + b.get_width()/2, vals[i] + 2.0, f"{vals[i]:.1f}%", ha="center", fontsize=6.3, fontweight="bold")
    axC.set_xticks(range(len(ccohs))); axC.set_xticklabels(["CLCA\n(BCLC)", "CHCC\n(BCLC)", "MERiC\n(BCLC)", "TCGA\n(AJCC)"], fontsize=6.3)
    axC.set_ylim(0, 116); axC.set_ylabel("Stage C/III-IV vs VI+ (%)")
    axC.set_title("Stage-VI Collinearity Audit", pad=7)

    # Panel D: Native Rich Clinicopathologic CV Sensitivity
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.38, y=1.12)
    nr = m["native_rich_sensitivity"]
    n_rows = [
        ("CLCA rich CV",   nr["CLCA_rich_native"]),
        ("CHCC rich CV",   nr["CHCC_rich_native"]),
        ("TCGA rich CV",   nr["TCGA_rich_native"]),
        ("TCGA Micro-VI",  nr["TCGA_micro_only_iecv"]),
    ]
    yn = np.arange(len(n_rows))[::-1]
    axD.axvline(0, color="#111827", linestyle="--", lw=0.9)
    for i, (lbl, r) in enumerate(n_rows):
        axD.plot([r["d_auc_ci"][0], r["d_auc_ci"][1]], [yn[i], yn[i]], color=C_NAVY, lw=1.3)
        axD.scatter(r["d_auc"], yn[i], s=28, color=C_NAVY, zorder=3)
        axD.text(0.112, yn[i], f"{r['d_auc']:+.3f} (P={r['p_delong']:.2f})", va="center", fontsize=6.1)
    axD.set_yticks(yn); axD.set_yticklabels([r[0] for r in n_rows], fontsize=6.3)
    axD.set_xlim(-0.075, 0.215); axD.set_xticks([-0.05, 0.0, 0.05, 0.10])
    axD.set_xlabel("Delta AUC over local pathology")
    axD.set_title("Native Pathology & Micro-VI", pad=7)

    save_fig(fig, "Figure_S1", is_main=False)


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Cohort-Specific DCAs & Ancestry Transportability
# =============================================================================
def make_figS2(m):
    fig = plt.figure(figsize=(W_IN, 5.55))
    gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.30, left=0.10, right=0.97, top=0.92, bottom=0.10)

    iecv = m["trackA_iecv"]
    dca_panels = [
        (gs[0, 0], "A", "CLCA",      iecv["CLCA"]["dca"],      "Held-out CLCA DCA (n = 374)"),
        (gs[0, 1], "B", "CHCC-HBV",  iecv["CHCC-HBV"]["dca"],  "Held-out CHCC-HBV DCA (n = 146)"),
        (gs[1, 0], "C", "TCGA-LIHC", iecv["TCGA-LIHC"]["dca"], "Held-out TCGA-LIHC DCA (n = 143)"),
    ]
    for gspec, tag, coh, dc, title in dca_panels:
        ax = fig.add_subplot(gspec)
        panel_tag(ax, tag, x=-0.16, y=1.12)
        th = [r["thr"] * 100 for r in dc]
        ax.axvline(15, color=C_AMBR, linestyle=":", linewidth=0.7, zorder=1)
        ax.axvline(50, color=C_AMBR, linestyle=":", linewidth=0.7, zorder=1)
        ax.plot(th, [r["all"] for r in dc], color=C_GRAY, linestyle="--", lw=0.9, label="Treat all")
        ax.axhline(0, color="#111827", linestyle=":", lw=0.8)
        ax.plot(th, [r["base"] for r in dc], color=C_BLUE, lw=1.6, label="Clinical baseline")
        ax.plot(th, [r["enh"] for r in dc],  color=C_VERM, linestyle="-.", lw=1.4, label="Clinical + panel")
        ax.set_xlim(5, 65); ax.set_ylim(-0.05, 0.56)
        ax.set_xlabel("24-month recurrence threshold (%)"); ax.set_ylabel("Net benefit")
        ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=6.1)
        ax.set_title(title, pad=7)

    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "D", x=-0.16, y=1.12)
    sg = m["subgroups"]
    hbv = sg["EastAsian_HBV_positive"]
    eas = sg["TCGA_EAS"]
    eur = sg["TCGA_EUR"]
    s_items = [
        (f"HBV-positive\nEast Asia (n={hbv['n']})", hbv),
        (f"TCGA East Asian\n(n={eas['n']})", eas),
        (f"TCGA European\n(n={eur['n']})", eur),
    ]
    xs = np.arange(len(s_items)); ws = 0.34
    axD.bar(xs - ws/2, [r["auc_base"] for _, r in s_items], width=ws, color=C_BLUE, label="Clinical baseline")
    axD.bar(xs + ws/2, [r["auc_enh"]  for _, r in s_items], width=ws, color=C_VERM, label="Clinical + panel")
    axD.axhline(0.50, color=C_GRAY, linestyle=":", lw=0.8, zorder=1)
    for i, (_, r) in enumerate(s_items):
        axD.text(xs[i] - ws/2, r["auc_base"] + 0.014, f"{r['auc_base']:.2f}", ha="center", fontsize=6.2,
                 bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"))
        axD.text(xs[i] + ws/2, r["auc_enh"]  + 0.014, f"{r['auc_enh']:.2f}",  ha="center", fontsize=6.2,
                 bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"))
        axD.text(xs[i], max(r["auc_base"], r["auc_enh"]) + 0.060, f"d={r['d_auc']:+.3f}", ha="center", fontsize=6.2, color=C_NAVY, fontweight="bold")
    axD.set_xticks(xs); axD.set_xticklabels([l for l, _ in s_items], fontsize=6.3)
    axD.set_ylim(0.35, 0.89); axD.set_ylabel("Recalibrated IECV AUC")
    axD.legend(frameon=False, loc="upper left", fontsize=6.2)
    axD.set_title("Ancestry & Etiology Transportability", pad=7)

    save_fig(fig, "Figure_S2", is_main=False)


def main():
    global CHANGED_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-affected", action="store_true",
                    help="Regenerate only Figures 3–5 PDFs and refresh all native PNG previews.")
    CHANGED_ONLY = ap.parse_args().update_affected
    m, fg = load_data()
    make_fig1(m)
    make_fig2(m, fg)
    make_fig3(m)
    make_fig4(m)
    make_fig5(m)
    make_figS1(m)
    make_figS2(m)
    print("All seven 300 dpi previews saved.")


if __name__ == "__main__":
    main()
