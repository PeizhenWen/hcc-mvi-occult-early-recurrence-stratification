#!/usr/bin/env python3
"""
Article 14 (v3.2 G2B-09) — Publication-Grade Nature Portfolio Figures (3 Main + 3 Supplementary)
  - Exact 170.0 mm width vector PDFs (100% embedded TrueType Times New Roman, Type 3 = 0, zero gridlines)
  - Nature lowercase bold subpanel labels (a, b, c, d) matching Fig. 1a..3d in manuscript
  - True Unicode minus (\u2212) and multiplication (\u00d7); human genes in italics
  - Every coordinate loaded deterministically from _WORK/03_results/v32_stats_ledger.json
  - Renders 300 DPI PNGs of all main & supplementary figures for mandatory Eyes-on-Plot visual QA
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, ".")
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK/03_results"
FIG_DIR = ROOT / "_WORK/04_figures_v32"
PREV_DIR = FIG_DIR / "previews"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm (Nature double-column width)

# Colorblind-safe Nature / Okabe-Ito palette
C_NAVY  = "#1B365D"
C_BLUE  = "#0072B2"
C_TEAL  = "#009E73"
C_VERM  = "#D55E00"
C_AMBR  = "#E69F00"
C_PURP  = "#882255"
C_SKY   = "#56B4E9"
C_GRAY  = "#5A626A"
C_LGRAY = "#D8DDE3"
C_BLACK = "#000000"

plt.rcParams.update({
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.4,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fmt(x: float, d: int = 3, signed: bool = False) -> str:
    q = Decimal(10) ** (-d)
    val = Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP)
    if val == 0:
        val = Decimal("0").quantize(q)
    s = f"{val:f}"
    if signed and val > 0:
        s = "+" + s
    return s.replace("-", "\u2212")


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return fmt(p, 3)


def fmt_p_eq(p: float) -> str:
    if p < 0.001:
        return " < 0.001"
    return f" = {fmt(p, 3)}"


def panel_tag(ax, letter: str, x: float = -0.15, y: float = 1.09):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            va="top", ha="left", color=C_BLACK)


def save_both(fig, name: str):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = PREV_DIR / f"{name}.png"
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate": None})
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({W_IN*25.4:.1f} mm) + 300 DPI PNG")


# ==============================================================================
# FIGURE 1: 7-Cohort Integrity Matrix, Platform Capture Asymmetry & MVI Biology
# ==============================================================================
def make_fig1(L: dict):
    fig = plt.figure(figsize=(W_IN, 6.75))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0],
                           left=0.145, right=0.975, top=0.94, bottom=0.08,
                           wspace=0.33, hspace=0.38)

    desc = L["descriptive_cohorts"]
    cohorts_ord = ["CHCC-HBV", "TCGA-LIHC", "CLCA", "INSERM-France", "AMC-Korea", "MERiC-Basel", "MSK-HCC"]
    y_lbls = [
        "CHCC-HBV (n=159)*",
        "TCGA-LIHC (n=369)*",
        "CLCA (n=494)\u2020",
        "INSERM (n=243)",
        "AMC-Korea (n=231)",
        "MERiC-Basel (n=114)",
        "MSK-HCC (n=289)",
    ]

    # --- Panel a: Cohort eligibility & follow-up integrity matrix ---
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "a", x=-0.38, y=1.10)
    cols = ["Stage", "Vasc.\ninv.", "AFP", "Dated\nRFS", "OS", r"$\it{TERT}$p"]
    # 2=complete/available, 1=partial/un-dated warning, 0=not recorded/assayed
    mat = [
        [2, 2, 2, 2, 2, 0],  # CHCC-HBV
        [2, 2, 2, 2, 2, 0],  # TCGA-LIHC
        [2, 2, 2, 1, 0, 2],  # CLCA (217 DF missing censor date -> 1!)
        [2, 2, 2, 0, 0, 2],  # INSERM
        [0, 0, 0, 2, 2, 0],  # AMC-Korea
        [2, 2, 0, 0, 2, 0],  # MERiC-Basel
        [0, 1, 0, 0, 2, 2],  # MSK-HCC (LVI partial n=82)
    ]
    for r_i, row in enumerate(mat):
        # Soft row separator for Primary vs Auxiliary
        if r_i == 2:
            axA.axhline(r_i - 0.5, color=C_NAVY, lw=0.8, ls="--", alpha=0.6)
        for c_i, val in enumerate(row):
            if val == 2:
                col_f = C_NAVY if r_i < 2 else C_BLUE
                axA.scatter(c_i, r_i, s=62, color=col_f, edgecolor=C_BLACK, lw=0.5, zorder=3)
            elif val == 1:
                axA.scatter(c_i, r_i, s=68, marker="^", color=C_AMBR, edgecolor=C_BLACK, lw=0.6, zorder=3)
            else:
                axA.scatter(c_i, r_i, s=56, facecolor="white", edgecolor="#9CA3AF", lw=0.8, zorder=3)

    axA.set_yticks(range(len(y_lbls)))
    axA.set_yticklabels(y_lbls, fontsize=6.4)
    axA.invert_yaxis()
    axA.set_xticks(range(len(cols)))
    axA.set_xticklabels(cols, fontsize=6.4)
    axA.set_xlim(-0.55, len(cols) - 0.45)
    axA.set_ylim(len(y_lbls) - 0.45, -0.55)
    axA.set_title("Cohort variable & censoring audit", pad=7)
    # Compact legend below panel a
    h1 = plt.Line2D([], [], marker="o", ls="", ms=5.5, mfc=C_NAVY, mec=C_BLACK, mew=0.5, label="Primary (*)")
    h2 = plt.Line2D([], [], marker="o", ls="", ms=5.5, mfc=C_BLUE, mec=C_BLACK, mew=0.5, label="Auxiliary")
    h3 = plt.Line2D([], [], marker="^", ls="", ms=5.8, mfc=C_AMBR, mec=C_BLACK, mew=0.5, label="Partial / un-dated\u2020")
    h4 = plt.Line2D([], [], marker="o", ls="", ms=5.2, mfc="white", mec="#9CA3AF", mew=0.8, label="Absent")
    axA.legend(handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=False, fontsize=5.9, handletextpad=0.3, columnspacing=0.8)

    # --- Panel b: Platform TERTp capture blind-spot & regional divergence ---
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "b", x=-0.18, y=1.10)
    short_b = ["CHCC\n(WES)", "TCGA\n(WES)", "CLCA\n(WGS)", "AMC\n(WES)", "INSERM\n(Sanger)", "MERiC\n(WES)", "MSK\n(Panel)"]
    ord_b = ["CHCC-HBV", "TCGA-LIHC", "CLCA", "AMC-Korea", "INSERM-France", "MERiC-Basel", "MSK-HCC"]
    x = np.arange(len(ord_b))
    w = 0.22
    tp53_v = [desc[c]["gene_pct"]["TP53"] for c in ord_b]
    ctnn_v = [desc[c]["gene_pct"]["CTNNB1"] for c in ord_b]
    tert_v = [desc[c]["gene_pct"]["TERTp"] for c in ord_b]

    axB.bar(x - w, tp53_v, width=w, color=C_VERM, edgecolor=C_BLACK, lw=0.45, label=r"$\it{TP53}$")
    axB.bar(x,     ctnn_v, width=w, color=C_TEAL, edgecolor=C_BLACK, lw=0.45, label=r"$\it{CTNNB1}$")
    axB.bar(x + w, tert_v, width=w, color=C_NAVY, edgecolor=C_BLACK, lw=0.45, label=r"$\it{TERT}$ promoter")

    # Mark 0% WES blind spots cleanly centered over the empty third bar slot
    for xi, tv in enumerate(tert_v):
        if tv == 0:
            axB.text(xi + w + 0.04, 1.5, "0*", ha="center", va="bottom", fontsize=5.5, color=C_GRAY, fontweight="bold")

    axB.axvline(3.5, color=C_GRAY, lw=0.7, ls=":")
    axB.text(1.5, 68.5, "East Asia / Mixed", ha="center", fontsize=6.1, color=C_GRAY, style="italic")
    axB.text(5.0, 68.5, "Western", ha="center", fontsize=6.1, color=C_GRAY, style="italic")
    axB.set_xticks(x)
    axB.set_xticklabels(short_b, fontsize=5.9)
    axB.set_ylabel("Mutation prevalence (%)")
    axB.set_ylim(0, 75)
    axB.set_title("Driver divergence & WES promoter gap", pad=7)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=6.2, columnspacing=0.9)

    # --- Panel c: CLCA three-tier histologic MVI coupling (n = 484) ---
    axC = fig.add_subplot(gs[1, 0])
    panel_tag(axC, "c", x=-0.22, y=1.10)
    m2 = L["clca_audit_and_mvi"]["m2_genomic_enrichment"]
    grades = ["M0\n(n=203)", "M1\n(n=154)", "M2\n(n=127)"]
    xg = np.arange(3)
    wg = 0.25
    v_pro = [m2["prolif"]["prev_m0"], m2["prolif"]["prev_m1"], m2["prolif"]["prev_m2"]]
    v_tr  = [m2["tp53_rb1"]["prev_m0"], m2["tp53_rb1"]["prev_m1"], m2["tp53_rb1"]["prev_m2"]]
    v_ct  = [m2["CTNNB1"]["prev_m0"], m2["CTNNB1"]["prev_m1"], m2["CTNNB1"]["prev_m2"]]

    b1 = axC.bar(xg - wg, v_pro, width=wg, color=C_VERM, edgecolor=C_BLACK, lw=0.5,
                 label=f"Proliferative (M2 OR {fmt(m2['prolif']['unadj']['or'],2)}, " + r"$\it{P}$" + f"{fmt_p_eq(m2['prolif']['unadj']['p'])})")
    b2 = axC.bar(xg,      v_tr,  width=wg, color=C_PURP, edgecolor=C_BLACK, lw=0.5,
                 label=r"$\it{TP53}$/$\it{RB1}$" + f" (OR {fmt(m2['tp53_rb1']['unadj']['or'],2)}, " + r"$\it{P}$" + f"{fmt_p_eq(m2['tp53_rb1']['unadj']['p'])})")
    b3 = axC.bar(xg + wg, v_ct,  width=wg, color=C_TEAL, edgecolor=C_BLACK, lw=0.5,
                 label=r"$\it{CTNNB1}$" + f" (OR {fmt(m2['CTNNB1']['unadj']['or'],2)}, " + r"$\it{P}$" + f"{fmt_p_eq(m2['CTNNB1']['unadj']['p'])})")

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            axC.text(rect.get_x() + rect.get_width() / 2, h + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=5.8, color=C_BLACK)

    axC.set_xticks(xg)
    axC.set_xticklabels(grades, fontsize=6.6)
    axC.set_ylabel("Prevalence in CLCA (%)")
    axC.set_ylim(0, 96)
    axC.set_title("CLCA histologic MVI grade coupling (n=484)", pad=7)
    axC.legend(loc="upper left", frameon=False, fontsize=5.7, handlelength=1.1, labelspacing=0.25)

    # --- Panel d: 6-cohort VI coupling random-effects meta-analysis (n = 1,314) ---
    axD = fig.add_subplot(gs[1, 1])
    panel_tag(axD, "d", x=-0.22, y=1.10)
    via = L["vi_coupling_6cohort"]
    c_order = ["CLCA", "CHCC-HBV", "TCGA-LIHC", "INSERM-France", "MERiC-Basel", "MSK-HCC"]
    c_disp = ["CLCA (n=484)*", "CHCC-HBV (n=159)*", "TCGA-LIHC (n=255)*",
              "INSERM (n=220)*", "MERiC-Basel (n=114)", "MSK-HCC (n=82)", "Pooled RE (n=1,314)"]
    ors = [via[c]["prolif"]["or"] for c in c_order] + [via["meta_prolif_6cohort"]["pooled"]]
    los = [via[c]["prolif"]["lo"] for c in c_order] + [via["meta_prolif_6cohort"]["lo"]]
    his = [via[c]["prolif"]["hi"] for c in c_order] + [via["meta_prolif_6cohort"]["hi"]]
    yy = np.arange(len(c_disp))

    axD.axvline(1.0, color=C_GRAY, lw=0.8, ls="--")
    for i in range(len(c_order)):
        axD.plot([los[i], his[i]], [yy[i], yy[i]], color=C_BLUE, lw=1.15)
        axD.scatter(ors[i], yy[i], s=26, color=C_BLUE, edgecolor=C_BLACK, lw=0.45, zorder=3)
    # Pooled diamond
    pm = len(c_order)
    axD.plot([los[pm], his[pm]], [yy[pm], yy[pm]], color=C_VERM, lw=1.6)
    axD.scatter(ors[pm], yy[pm], s=46, marker="D", color=C_VERM, edgecolor=C_BLACK, lw=0.6, zorder=4)
    axD.axhline(pm - 0.5, color=C_LGRAY, lw=0.7)

    # Numeric annotations on right
    axD.set_xscale("log")
    axD.set_xlim(0.20, 48.0)
    axD.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    axD.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0", "8.0"], fontsize=6.4)
    for i in range(len(c_disp)):
        fw = "bold" if i == pm else "normal"
        axD.text(11.5, yy[i], f"{fmt(ors[i],2)} ({fmt(los[i],2)}\u2013{fmt(his[i],2)})",
                 va="center", ha="left", fontsize=5.8, fontweight=fw, color=C_BLACK)
    axD.set_yticks(yy)
    axD.set_yticklabels(c_disp, fontsize=6.2)
    axD.invert_yaxis()
    axD.set_xlabel("Odds ratio for vascular invasion (log scale)")
    meta = via["meta_prolif_6cohort"]
    axD.set_title("Proliferative vs VI (" + r"$\it{P}$" + f"{fmt_p_eq(meta['p'])}, " + r"$\it{I}^2$" + f" = {fmt(meta['i2']*100,1)}%)", pad=7)

    save_both(fig, "Figure_1")


# ==============================================================================
# FIGURE 2: Bidirectional Cross-Cohort Competing-Risk External Validation (N=382)
# ==============================================================================
def make_fig2(L: dict):
    fig = plt.figure(figsize=(W_IN, 7.25))
    gs_top = gridspec.GridSpec(1, 2, left=0.105, right=0.975, top=0.945, bottom=0.585, wspace=0.26)
    gs_bot = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.0], left=0.295, right=0.975, top=0.475, bottom=0.08, wspace=0.34)

    r = L["r_competing_risk"]
    pr = r["primary_bidirectional"]
    bt = r["bootstrap_2000"]
    aj = r["aalen_johansen_curves"]

    # --- Panel a: CHCC-HBV Aalen-Johansen 24-month CIF (n=159) ---
    axA = fig.add_subplot(gs_top[0, 0])
    panel_tag(axA, "a", x=-0.18, y=1.10)
    ch_aj = aj["CHCC-HBV_primary_cc"]
    styles_ch = [
        ("Thrombus-positive", C_VERM, "-", 1.6, "Thrombus+"),
        ("Thrombus-negative, proliferative", C_BLUE, "-", 1.4, "Thrombus\u2212, Prolif."),
        ("Thrombus-negative, other", C_TEAL, "--", 1.4, "Thrombus\u2212, Non-prolif."),
    ]
    for key, col, ls, lw, short in styles_ch:
        c = ch_aj["curves"][key]
        axA.step(c["t"], np.array(c["cif"]) * 100, where="post", color=col, ls=ls, lw=lw,
                 label=f"{short} (n={c['n']}; {c['cif24']*100:.1f}%)")
    axA.set_xlim(0, 24.5)
    axA.set_ylim(0, 90)
    axA.set_xticks([0, 6, 12, 18, 24])
    axA.set_xlabel("Time after resection (months)")
    axA.set_ylabel("Cumulative recurrence incidence (%)")
    axA.set_title("CHCC-HBV competing-risk CIF (n=159)", pad=6)
    axA.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.6)
    axA.text(0.97, 0.06,
             "3-group Gray " + r"$\it{P}$" + f"{fmt_p_eq(ch_aj['gray_test_3grp_p'])}\n"
             + "Thrombus\u2212 pair " + r"$\it{P}$" + f"{fmt_p_eq(ch_aj['gray_test_neg_pair_p'])}\n"
             + "Competing deaths: 13",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=5.9, color=C_GRAY)

    # --- Panel b: TCGA-LIHC Aalen-Johansen 24-month CIF (n=223) ---
    axB = fig.add_subplot(gs_top[0, 1])
    panel_tag(axB, "b", x=-0.16, y=1.10)
    tc_aj = aj["TCGA-LIHC_primary_cc"]
    styles_tc = [
        ("Vascular invasion", C_VERM, "-", 1.6, "Vascular invasion+"),
        ("No vascular invasion, proliferative", C_BLUE, "-", 1.4, "No VI, Prolif."),
        ("No vascular invasion, other", C_TEAL, "--", 1.4, "No VI, Non-prolif."),
    ]
    for key, col, ls, lw, short in styles_tc:
        c = tc_aj["curves"][key]
        axB.step(c["t"], np.array(c["cif"]) * 100, where="post", color=col, ls=ls, lw=lw,
                 label=f"{short} (n={c['n']}; {c['cif24']*100:.1f}%)")
    axB.set_xlim(0, 24.5)
    axB.set_ylim(0, 90)
    axB.set_xticks([0, 6, 12, 18, 24])
    axB.set_xlabel("Time after resection (months)")
    axB.set_ylabel("Cumulative recurrence incidence (%)")
    axB.set_title("TCGA-LIHC competing-risk CIF (n=223)", pad=6)
    axB.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.6)
    axB.text(0.97, 0.06,
             "3-group Gray " + r"$\it{P}$" + f"{fmt_p_eq(tc_aj['gray_test_3grp_p'])}\n"
             + "No-VI pair " + r"$\it{P}$" + f"{fmt_p_eq(tc_aj['gray_test_neg_pair_p'])}\n"
             + "Competing deaths: 21",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=5.9, color=C_GRAY)

    # --- Panel c: Bidirectional External Delta td-AUC Forest Plot ---
    axC = fig.add_subplot(gs_bot[0, 0])
    panel_tag(axC, "c", x=-0.88, y=1.08)
    s_all = r["sensitivities"]
    amc_o = r["amc_sensitivity"]["oof_cv"]

    f_rows = [
        ("Pooled external, raw (N=382)", pr["pooled_raw"]["d_auc"], bt["d_auc_pl_raw"]["lo"], bt["d_auc_pl_raw"]["hi"], C_NAVY, True),
        ("Pooled external, recal. (N=382)", pr["pooled_rec"]["d_auc"], bt["d_auc_pl_rec"]["lo"], bt["d_auc_pl_rec"]["hi"], C_NAVY, False),
        ("CHCC \u2192 TCGA (n=223)", pr["chcc_to_tcga_raw"]["d_auc"], bt["d_auc_tc"]["lo"], bt["d_auc_tc"]["hi"], C_BLUE, False),
        ("TCGA \u2192 CHCC (n=159)", pr["tcga_to_chcc_raw"]["d_auc"], bt["d_auc_ch"]["lo"], bt["d_auc_ch"]["hi"], C_BLUE, False),
        ("Invasion-negative (n=267)", pr["vi_negative_raw"]["d_auc"], bt["d_auc_vi0_raw"]["lo"], bt["d_auc_vi0_raw"]["hi"], C_VERM, False),
        ("Pooled: TCGA pure-HCC (N=377)", s_all["tcga_pure_hcc_resection"]["pooled_raw"]["d_auc"],
         s_all["tcga_pure_hcc_resection"]["boot_pooled_raw"]["d_auc"]["lo"],
         s_all["tcga_pure_hcc_resection"]["boot_pooled_raw"]["d_auc"]["hi"], C_TEAL, False),
        ("Pooled: TCGA micro-VI (N=369)", s_all["tcga_microvascular_only"]["pooled_raw"]["d_auc"],
         s_all["tcga_microvascular_only"]["boot_pooled_raw"]["d_auc"]["lo"],
         s_all["tcga_microvascular_only"]["boot_pooled_raw"]["d_auc"]["hi"], C_TEAL, False),
        (r"Narrow $\it{TP53}$/$\it{RB1}$ (N=382)", s_all["narrow_tp53_rb1"]["pooled_raw"]["d_auc"],
         s_all["narrow_tp53_rb1"]["boot_pooled_raw"]["d_auc"]["lo"],
         s_all["narrow_tp53_rb1"]["boot_pooled_raw"]["d_auc"]["hi"], C_PURP, False),
        ("5-gene vector (N=382)", s_all["five_gene_vector"]["pooled_raw"]["d_auc"],
         s_all["five_gene_vector"]["boot_pooled_raw"]["d_auc"]["lo"],
         s_all["five_gene_vector"]["boot_pooled_raw"]["d_auc"]["hi"], C_PURP, False),
        ("AMC-Korea 10\u00d75 internal CV (n=231)", amc_o["d_auc"], amc_o["d_auc_boot"]["lo"], amc_o["d_auc_boot"]["hi"], C_GRAY, False),
    ]
    yy = np.arange(len(f_rows))
    axC.axvline(0.0, color=C_BLACK, lw=0.8, ls="-")
    axC.axvline(0.02, color=C_VERM, lw=0.8, ls="--", alpha=0.85)
    axC.text(0.022, 0.25, "+0.02", fontsize=5.8, color=C_VERM, fontweight="bold", va="center")
    for i, (lbl, est, lo, hi, col, is_diam) in enumerate(f_rows):
        axC.plot([lo, hi], [i, i], color=col, lw=1.25)
        mk = "D" if is_diam else "o"
        sz = 36 if is_diam else 24
        axC.scatter(est, i, s=sz, marker=mk, color=col, edgecolor=C_BLACK, lw=0.45, zorder=3)
        axC.text(0.082, i, f"{fmt(est,3,True)}", va="center", ha="left", fontsize=5.9,
                 fontweight="bold" if is_diam else "normal", color=C_BLACK)
    axC.axhline(4.5, color=C_LGRAY, lw=0.7, ls=":")
    axC.axhline(8.5, color=C_GRAY, lw=0.7, ls="--", alpha=0.6)
    axC.set_yticks(yy)
    axC.set_yticklabels([r[0] for r in f_rows], fontsize=5.7)
    axC.invert_yaxis()
    axC.set_xlim(-0.10, 0.125)
    axC.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08])
    axC.set_xlabel(r"24-month competing-risk $\Delta$td-AUC (95% CI)")
    axC.set_title("Change in 24-month discrimination", pad=6)

    # --- Panel d: Competing-risk External Calibration Curves (Pooled N=382) ---
    axD = fig.add_subplot(gs_bot[0, 1])
    panel_tag(axD, "d", x=-0.22, y=1.08)
    axD.plot([0, 0.90], [0, 0.90], color=C_GRAY, lw=0.85, ls="--", label="Ideal calibration")

    def plot_cal(bins, col, mk, ls, lbl):
        px = [b["pred"] for b in bins]
        oy = [b["obs"] for b in bins]
        yerr_lo = [max(0.0, b["obs"] - b["obs_lo"]) for b in bins]
        yerr_hi = [max(0.0, b["obs_hi"] - b["obs"]) for b in bins]
        axD.errorbar(px, oy, yerr=[yerr_lo, yerr_hi], fmt=mk + ls, color=col,
                     ms=4.2, lw=1.2, elinewidth=0.75, capsize=2.0, label=lbl, zorder=3)

    plot_cal(pr["calib_bins_pooled_raw_base"], C_BLUE, "o", "-",
             f"Baseline raw (slope {fmt(pr['pooled_raw']['cal_slope_base'],2)})")
    plot_cal(pr["calib_bins_pooled_raw_enh"],  C_VERM, "s", "-",
             f"+DNA Panel raw (slope {fmt(pr['pooled_raw']['cal_slope_enh'],2)})")
    plot_cal(pr["calib_bins_pooled_rec_enh"],  C_TEAL, "^", ":",
             f"+DNA Panel recal. (int {fmt(pr['pooled_rec']['cal_int_enh'],2)})")

    axD.set_xlim(0.05, 0.88)
    axD.set_ylim(0.05, 0.88)
    axD.set_xticks([0.2, 0.4, 0.6, 0.8])
    axD.set_yticks([0.2, 0.4, 0.6, 0.8])
    axD.set_xlabel("Predicted 24-month CIF (out-of-cohort)")
    axD.set_ylabel("Observed Aalen\u2013Johansen 24-month CIF")
    axD.set_title("External calibration (pooled N=382)", pad=6)
    axD.legend(loc="upper left", frameon=False, fontsize=5.8, handlelength=1.6)
    axD.text(0.97, 0.05,
             f"IPCW Brier: {fmt(pr['pooled_raw']['brier_base'],3)} \u2192 {fmt(pr['pooled_raw']['brier_enh'],3)}\n"
             f"\u0394Brier = {fmt(pr['pooled_raw']['d_brier'],3,True)} "
             f"({fmt(bt['d_br_pl_raw']['lo'],3,True)} to {fmt(bt['d_br_pl_raw']['hi'],3,True)})",
             transform=axD.transAxes, ha="right", va="bottom", fontsize=5.8, color=C_BLACK)

    save_both(fig, "Figure_2")


# ==============================================================================
# FIGURE 3: Competing-Risk DCA, Fine-Gray sHRs & Extended Genomic Stress-Tests
# ==============================================================================
def make_fig3(L: dict):
    fig = plt.figure(figsize=(W_IN, 7.25))
    gs_top = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.0], left=0.11, right=0.975, top=0.945, bottom=0.585, wspace=0.38)
    gs_bot = gridspec.GridSpec(1, 2, width_ratios=[0.90, 1.0], left=0.145, right=0.975, top=0.455, bottom=0.105, wspace=0.72)

    r = L["r_competing_risk"]
    pr = r["primary_bidirectional"]
    bt = r["bootstrap_2000"]
    ext = L["extended_stress_tests"]
    clca_w = L["clca_audit_and_mvi"]

    # --- Panel a: Pooled Bidirectional Competing-Risk Decision Curve Analysis ---
    axA = fig.add_subplot(gs_top[0, 0])
    panel_tag(axA, "a", x=-0.20, y=1.10)
    dc = pr["dca_curve_pooled_raw"]
    thrs = np.array([x["thr"] * 100 for x in dc])
    nb_all = np.array([x["all"] for x in dc])
    nb_base = np.array([x["base"] for x in dc])
    nb_enh = np.array([x["enh"] for x in dc])

    axA.axvspan(20, 40, color="#EEF2F7", alpha=0.85, zorder=0)
    axA.axvline(30, color=C_GRAY, lw=0.8, ls=":", zorder=1)
    axA.axhline(0.0, color=C_BLACK, lw=0.75, ls="-", label="Treat none")
    axA.plot(thrs, nb_all, color=C_GRAY, lw=1.0, ls="--", label="Treat all")
    axA.plot(thrs, nb_base, color=C_BLUE, lw=1.55, label="Clinical baseline")
    axA.plot(thrs, nb_enh, color=C_VERM, lw=1.45, ls="-.", label="Clinical + DNA panel")
    axA.text(29.0, 0.355, "Primary\n30% thr.", fontsize=5.7, color=C_GRAY, va="top", ha="right")

    axA.set_xlim(10, 60)
    axA.set_ylim(-0.04, 0.38)
    axA.set_xlabel("24-month recurrence threshold probability (%)")
    axA.set_ylabel("Competing-risk net benefit")
    axA.set_title("Decision curve analysis (pooled N=382)", pad=6)
    axA.legend(loc="upper right", frameon=False, fontsize=5.8, handlelength=1.5)

    # --- Panel b: Incremental Net Benefit per 1,000 at 30% Primary Threshold ---
    axB = fig.add_subplot(gs_top[0, 1])
    panel_tag(axB, "b", x=-0.30, y=1.10)
    nb_rows = [
        ("Pooled raw\n(N=382)", pr["pooled_raw"]["nb"]["0.30"]["delta"] * 1000, bt["d_nb30_pl"]["lo"] * 1000, bt["d_nb30_pl"]["hi"] * 1000, C_NAVY),
        ("Pooled recal.\n(N=382)", pr["pooled_rec"]["nb"]["0.30"]["delta"] * 1000, bt["d_nb30_pl_rec"]["lo"] * 1000, bt["d_nb30_pl_rec"]["hi"] * 1000, C_NAVY),
        ("CHCC \u2192 TCGA\n(n=223)", pr["chcc_to_tcga_raw"]["nb"]["0.30"]["delta"] * 1000, bt["d_nb30_tc"]["lo"] * 1000, bt["d_nb30_tc"]["hi"] * 1000, C_BLUE),
        ("TCGA \u2192 CHCC\n(n=159)", pr["tcga_to_chcc_raw"]["nb"]["0.30"]["delta"] * 1000, bt["d_nb30_ch"]["lo"] * 1000, bt["d_nb30_ch"]["hi"] * 1000, C_BLUE),
        ("Invasion-neg.\n(n=267)", pr["vi_negative_raw"]["nb"]["0.30"]["delta"] * 1000, bt["d_nb30_vi0"]["lo"] * 1000, bt["d_nb30_vi0"]["hi"] * 1000, C_VERM),
    ]
    yb = np.arange(len(nb_rows))
    axB.axvline(0.0, color=C_BLACK, lw=0.8)
    for i, (lbl, est, lo, hi, col) in enumerate(nb_rows):
        axB.plot([lo, hi], [i, i], color=col, lw=1.35)
        axB.scatter(est, i, s=34, color=col, edgecolor=C_BLACK, lw=0.5, zorder=3)
        axB.text(55, i, f"{fmt(est,1,True)}", va="center", ha="left", fontsize=6.0,
                 fontweight="bold" if i == 0 else "normal")
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in nb_rows], fontsize=6.0)
    axB.invert_yaxis()
    axB.set_xlim(-88, 86)
    axB.set_xticks([-80, -40, 0, 40])
    axB.set_xlabel(r"$\Delta$Net benefit per 1,000 patients at 30% (95% CI)")
    axB.set_title("Incremental clinical net benefit", pad=6)

    # --- Panel c: Multivariable Fine-Gray sHR (CHCC vs TCGA vs Pooled RE) ---
    axC = fig.add_subplot(gs_bot[0, 0])
    panel_tag(axC, "c", x=-0.36, y=1.10)
    vars_plot = [
        ("non_early_stage", "Non-early stage"),
        ("vi", "Vascular invasion"),
        ("logafp", r"log$_{10}$(AFP+1)"),
        ("prolif", "Proliferative"),
        ("ctnnb1_class", r"$\it{CTNNB1}$-only"),
        ("tp53_rb1", r"$\it{TP53}$/$\it{RB1}$*"),
    ]
    fg_meta = r["fine_gray_shr_meta"]
    ch_m = pr["model_chcc_full"]
    tc_m = pr["model_tcga_full"]
    ch_tr = r["sensitivities"]["narrow_tp53_rb1"]["model_chcc_full"]["tp53_rb1"]
    tc_tr = r["sensitivities"]["narrow_tp53_rb1"]["model_tcga_full"]["tp53_rb1"]

    axC.axvline(1.0, color=C_GRAY, lw=0.8, ls="--")
    for idx, (vk, vlbl) in enumerate(vars_plot):
        c_d = ch_tr if vk == "tp53_rb1" else ch_m[vk]
        t_d = tc_tr if vk == "tp53_rb1" else tc_m[vk]
        p_d = fg_meta[vk]
        for dy, dd, col, mk in [(-0.22, c_d, C_BLUE, "o"), (0.0, t_d, C_TEAL, "s"), (0.22, p_d, C_VERM, "D")]:
            axC.plot([dd["lo"], dd["hi"]], [idx + dy, idx + dy], color=col, lw=1.0)
            axC.scatter(dd["shr"], idx + dy, s=22 if mk != "D" else 26, marker=mk, color=col, edgecolor=C_BLACK, lw=0.4, zorder=3)

    axC.set_xscale("log")
    axC.set_xlim(0.45, 7.2)
    axC.set_xticks([0.5, 1.0, 2.0, 4.0])
    axC.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])
    axC.set_yticks(range(len(vars_plot)))
    axC.set_yticklabels([x[1] for x in vars_plot], fontsize=6.1)
    axC.invert_yaxis()
    axC.set_xlabel("Fine\u2013Gray sHR for 24-month recurrence")
    axC.set_title("Subdistribution hazards (unrounded)", pad=6)
    lc = [
        plt.Line2D([], [], marker="o", ls="-", lw=1.0, ms=4.2, color=C_BLUE, mec=C_BLACK, mew=0.4, label="CHCC-HBV"),
        plt.Line2D([], [], marker="s", ls="-", lw=1.0, ms=4.2, color=C_TEAL, mec=C_BLACK, mew=0.4, label="TCGA-LIHC"),
        plt.Line2D([], [], marker="D", ls="-", lw=1.0, ms=4.5, color=C_VERM, mec=C_BLACK, mew=0.4, label="Pooled RE"),
    ]
    axC.legend(handles=lc, loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3,
               frameon=False, fontsize=5.7, columnspacing=0.7, handletextpad=0.3)

    # --- Panel d: Extended Genomic Stress-Test Forest Plot ---
    axD = fig.add_subplot(gs_bot[0, 1])
    panel_tag(axD, "d", x=-0.68, y=1.10)
    cna = ext["cna_fga"]
    r14 = L["python_additional_sensitivities"]["ridge_14gene_fine_gray"]["pooled_raw"]
    stress_rows = [
        ("14-gene L2 Fine\u2013Gray (N=382)", r14["d_auc"], r14["d_auc_ci"][0], r14["d_auc_ci"][1], C_NAVY, "\u0394td-AUC"),
        ("CNAs: AMC DFS (n=231)", cna["AMC-Korea"]["c_increment"]["d_c_corrected"], cna["AMC-Korea"]["c_increment"]["d_c_ci"][0], cna["AMC-Korea"]["c_increment"]["d_c_ci"][1], C_BLUE, "\u0394C"),
        ("CNAs+FGA: TCGA DFS (n=221)", cna["TCGA-LIHC"]["c_increment"]["d_c_corrected"], cna["TCGA-LIHC"]["c_increment"]["d_c_ci"][0], cna["TCGA-LIHC"]["c_increment"]["d_c_ci"][1], C_BLUE, "\u0394C"),
        ("CNAs+FGA: MSK OS (n=260)", cna["MSK-HCC"]["c_increment"]["d_c_corrected"], cna["MSK-HCC"]["c_increment"]["d_c_ci"][0], cna["MSK-HCC"]["c_increment"]["d_c_ci"][1], C_BLUE, "\u0394C"),
        ("Panel: MERiC OS (n=114)", ext["MERiC-Basel_OS"]["d_c_corrected"], ext["MERiC-Basel_OS"]["d_c_ci"][0], ext["MERiC-Basel_OS"]["d_c_ci"][1], C_TEAL, "\u0394C"),
        ("Panel: MSK OS (n=261)", ext["MSK-HCC_OS"]["d_c_corrected"], ext["MSK-HCC_OS"]["d_c_ci"][0], ext["MSK-HCC_OS"]["d_c_ci"][1], C_TEAL, "\u0394C"),
        ("INSERM VI CV (n=218)", ext["INSERM_VI_CV"]["d_auc"], ext["INSERM_VI_CV"]["d_auc_ci"][0], ext["INSERM_VI_CV"]["d_auc_ci"][1], C_PURP, "\u0394AUC"),
        (r"CLCA $\it{TERT}$p admin.* (n=374)", clca_w["exploratory_tertp_admin_bound"]["d_auc"], clca_w["exploratory_tertp_admin_bound"]["d_auc_ci"][0], clca_w["exploratory_tertp_admin_bound"]["d_auc_ci"][1], C_GRAY, "\u0394AUC"),
        ("CLCA 4 WGS admin.* (n=374)", clca_w["exploratory_wgs_admin_bound"]["d_auc"], clca_w["exploratory_wgs_admin_bound"]["d_auc_ci"][0], clca_w["exploratory_wgs_admin_bound"]["d_auc_ci"][1], C_GRAY, "\u0394AUC"),
    ]
    axD.axvline(0.0, color=C_BLACK, lw=0.8)
    axD.axvline(0.02, color=C_VERM, lw=0.75, ls="--", alpha=0.85)
    axD.axhline(6.5, color=C_GRAY, lw=0.7, ls="--", alpha=0.65)
    for i, (lbl, est, lo, hi, col, metric) in enumerate(stress_rows):
        axD.plot([lo, hi], [i, i], color=col, lw=1.2)
        axD.scatter(est, i, s=26, color=col, edgecolor=C_BLACK, lw=0.45, zorder=3)
        axD.text(0.078, i, f"{fmt(est,3,True)}", va="center", ha="left", fontsize=5.8, color=C_BLACK)
    axD.set_yticks(range(len(stress_rows)))
    axD.set_yticklabels([x[0] for x in stress_rows], fontsize=5.7)
    axD.invert_yaxis()
    axD.set_xlim(-0.085, 0.128)
    axD.set_xticks([-0.06, -0.03, 0.0, 0.03, 0.06])
    axD.set_xlabel("Incremental discrimination (95% CI)")
    axD.set_title("Extended genomic analyses", pad=6)

    save_both(fig, "Figure_3")


# ==============================================================================
# SUPPLEMENTARY FIGURE 1: CLCA Censoring-Integrity Audit & Staging Collinearity
# ==============================================================================
def make_fig_s1(L: dict):
    fig = plt.figure(figsize=(W_IN, 3.65))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], left=0.11, right=0.97,
                           top=0.88, bottom=0.18, wspace=0.32)

    ca = L["clca_audit_and_mvi"]
    collin = L["staging_collinearity_audit"]

    # Panel a: CLCA n=494 follow-up disposition
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "a", x=-0.16, y=1.12)
    cats = ["Recurred\n\u226424 mo\n(dated)", "Recurred\n>24 mo\n(dated)", "Disease-free\n(no censor\ndate)", "Recurrence\nstatus\nmissing"]
    vals = [ca["n_dated_rec_le24m"], ca["n_dated_rec_gt24m"],
            ca["n_disease_free_missing_censor_date"], ca["n_recurrence_status_na"]]
    cols = [C_BLUE, C_TEAL, C_VERM, C_GRAY]
    bars = axA.bar(range(4), vals, color=cols, edgecolor=C_BLACK, lw=0.6, width=0.62)
    for rect, v in zip(bars, vals):
        pct = 100.0 * v / ca["n_total"]
        axA.text(rect.get_x() + rect.get_width() / 2, v + 5, f"{v}\n({pct:.1f}%)",
                 ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    axA.set_xticks(range(4))
    axA.set_xticklabels(cats, fontsize=6.1)
    axA.set_ylim(0, 275)
    axA.set_ylabel("CLCA patients (n)")
    axA.set_title("CLCA follow-up & censoring integrity audit (n=494)", pad=7)

    # Panel b: Staging vs VI collinearity
    axB = fig.add_subplot(gs[0, 1])
    panel_tag(axB, "b", x=-0.18, y=1.12)
    cohs = ["CLCA\n(BCLC C)", "CHCC-HBV\n(BCLC C)", "TCGA-LIHC\n(AJCC III\u2013IV)"]
    keys = ["CLCA", "CHCC-HBV", "TCGA-LIHC"]
    concs = [collin[k]["concordance_stage2_vi_pct"] for k in keys]
    barsB = axB.bar(range(3), concs, color=[C_VERM, C_AMBR, C_BLUE], edgecolor=C_BLACK, lw=0.6, width=0.55)
    for rect, v in zip(barsB, concs):
        axB.text(rect.get_x() + rect.get_width() / 2, v + 2.0, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    axB.axhline(95.0, color=C_GRAY, lw=0.75, ls="--")
    axB.set_xticks(range(3))
    axB.set_xticklabels(cohs, fontsize=6.3)
    axB.set_ylim(0, 118)
    axB.set_ylabel("Stage\u2013vascular invasion concordance (%)")
    axB.set_title("Collinearity audit justifying non-early stage", pad=7)

    save_both(fig, "Figure_S1")


# ==============================================================================
# SUPPLEMENTARY FIGURE 2: 14-Gene Landscape Heatmap & 5-Cohort OS Meta-Analysis
# ==============================================================================
def make_fig_s2(L: dict):
    fig = plt.figure(figsize=(W_IN, 6.55))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], left=0.19, right=0.95,
                           top=0.94, bottom=0.09, hspace=0.44)

    # Panel a: 14-gene core coding-exon + TERTp heatmap
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "a", x=-0.22, y=1.10)
    desc = L["descriptive_cohorts"]
    genes = ["TP53", "CTNNB1", "AXIN1", "ARID1A", "RB1", "ARID2", "KEAP1", "TSC2", "NFE2L2",
             "CDKN2A", "PTEN", "TSC1", "PIK3CA", "BAP1", "TERTp"]
    g_lbls = [rf"$\it{{{g}}}$" if g != "TERTp" else r"$\it{TERT}$p*" for g in genes]
    cohs_h = ["CHCC-HBV", "TCGA-LIHC", "CLCA", "AMC-Korea", "INSERM-France", "MERiC-Basel", "MSK-HCC"]
    c_lbls = ["CHCC-HBV", "TCGA-LIHC", "CLCA", "AMC-Korea", "INSERM", "MERiC-Basel", "MSK-HCC"]
    H = np.array([[desc[c]["gene_pct"][g] for g in genes] for c in cohs_h])
    im = axA.imshow(H, cmap="YlGnBu", aspect="auto", vmin=0, vmax=60)
    axA.axvline(13.5, color=C_VERM, lw=1.4, ls="--")
    for r_i in range(len(cohs_h)):
        for c_i in range(len(genes)):
            v = H[r_i, c_i]
            txt = "NA" if (c_i == 14 and v == 0) else fmt(v, 0)
            tc = "white" if v >= 32 else C_BLACK
            axA.text(c_i, r_i, txt, ha="center", va="center", fontsize=5.8, color=tc)
    axA.set_xticks(range(len(genes)))
    axA.set_xticklabels(g_lbls, rotation=38, ha="right", fontsize=6.2)
    axA.set_yticks(range(len(c_lbls)))
    axA.set_yticklabels(c_lbls, fontsize=6.3)
    cbar = fig.colorbar(im, ax=axA, fraction=0.024, pad=0.02)
    cbar.set_label("Prevalence (%)", fontsize=6.4)
    cbar.ax.tick_params(labelsize=6.0)
    axA.set_title(r"Harmonized 14-gene coding-exon core (left) vs covered-only $\it{TERT}$ promoter (right)", pad=7)

    # Panel b: 5-cohort OS meta-analysis (TP53/RB1 vs 4-gene Proliferative)
    axB = fig.add_subplot(gs[1, 0])
    panel_tag(axB, "b", x=-0.22, y=1.10)
    osm = L["os_meta_5cohort"]
    cohs_os = ["AMC-Korea", "CHCC-HBV", "TCGA-LIHC", "MERiC-Basel", "MSK-HCC"]
    lbls_os = [f"{c} (n={osm[c]['n']}, {osm[c]['deaths']} deaths)" for c in cohs_os] + ["Pooled RE (N=1,010, 407 deaths)"]
    axB.axvline(1.0, color=C_GRAY, lw=0.8, ls="--")
    for i, c in enumerate(cohs_os):
        for dy, key, col, mk in [(-0.15, "tp53_rb1", C_VERM, "o"), (0.15, "prolif", C_BLUE, "s")]:
            d0 = osm[c][key]
            axB.plot([d0["lo"], d0["hi"]], [i + dy, i + dy], color=col, lw=1.1)
            axB.scatter(d0["hr"], i + dy, s=24, marker=mk, color=col, edgecolor=C_BLACK, lw=0.45, zorder=3)
    pm = len(cohs_os)
    axB.axhline(pm - 0.5, color=C_LGRAY, lw=0.75)
    for dy, mkey, col in [(-0.15, "meta_tp53_rb1", C_VERM), (0.15, "meta_prolif", C_BLUE)]:
        dm = osm[mkey]
        axB.plot([dm["lo"], dm["hi"]], [pm + dy, pm + dy], color=col, lw=1.6)
        axB.scatter(dm["pooled"], pm + dy, s=42, marker="D", color=col, edgecolor=C_BLACK, lw=0.55, zorder=4)
        axB.text(4.15, pm + dy, f"{fmt(dm['pooled'],2)} ({fmt(dm['lo'],2)}\u2013{fmt(dm['hi'],2)}, " + r"$\it{P}$" + f"{fmt_p_eq(dm['p'])})",
                 va="center", ha="left", fontsize=6.0, fontweight="bold", color=col)
    axB.set_xscale("log")
    axB.set_xlim(0.25, 13.5)
    axB.set_xticks([0.5, 1.0, 2.0, 4.0])
    axB.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])
    axB.set_yticks(range(len(lbls_os)))
    axB.set_yticklabels(lbls_os, fontsize=6.2)
    axB.invert_yaxis()
    axB.set_xlabel("Multivariable Cox adjusted hazard ratio for overall survival (log scale)")
    axB.set_title("Five-cohort overall survival meta-analysis (secondary biological anchor)", pad=7)
    l_os = [
        plt.Line2D([], [], marker="o", ls="-", lw=1.1, ms=4.5, color=C_VERM, mec=C_BLACK, mew=0.45,
                   label=r"$\it{TP53}$/$\it{RB1}$ ($\it{I}^2$=0.0%)"),
        plt.Line2D([], [], marker="s", ls="-", lw=1.1, ms=4.5, color=C_BLUE, mec=C_BLACK, mew=0.45,
                   label=r"4-gene Proliferative ($\it{I}^2$=31.7%)"),
    ]
    axB.legend(handles=l_os, loc="upper right", frameon=False, fontsize=6.1)

    save_both(fig, "Figure_S2")


# ==============================================================================
# SUPPLEMENTARY FIGURE 3: AMC-Korea Sensitivity & Direction-Specific DCA
# ==============================================================================
def make_fig_s3(L: dict):
    fig = plt.figure(figsize=(W_IN, 3.75))
    gs = gridspec.GridSpec(1, 3, left=0.145, right=0.98, top=0.87, bottom=0.17, wspace=0.40)
    r = L["r_competing_risk"]
    pr = r["primary_bidirectional"]
    amc = r["amc_sensitivity"]

    # Panel a: AMC-Korea Fine-Gray sHR sensitivity (n=231)
    axA = fig.add_subplot(gs[0, 0])
    panel_tag(axA, "a", x=-0.42, y=1.12)
    am_rows = [
        ("Age (per yr)", amc["model_full"]["age"]),
        ("Cirrhosis", amc["model_full"]["cirrhosis"]),
        ("Grade III\u2013IV", amc["model_full"]["grade_high"]),
        ("Proliferative", amc["model_full"]["prolif"]),
        (r"$\it{CTNNB1}$-only", amc["model_full"]["ctnnb1_class"]),
        (r"$\it{TP53}$/$\it{RB1}$", amc["model_tp53_rb1"]["tp53_rb1"]),
        (r"$\it{RB1}$ alone", amc["model_rb1"]["RB1"]),
    ]
    axA.axvline(1.0, color=C_GRAY, lw=0.75, ls="--")
    for i, (lbl, d0) in enumerate(am_rows):
        col = C_VERM if i == 6 else (C_BLUE if i < 3 else C_PURP)
        axA.plot([d0["lo"], d0["hi"]], [i, i], color=col, lw=1.15)
        axA.scatter(d0["shr"], i, s=22, color=col, edgecolor=C_BLACK, lw=0.45, zorder=3)
    axA.set_xscale("log")
    axA.set_xlim(0.24, 9.5)
    axA.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    axA.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    axA.set_yticks(range(len(am_rows)))
    axA.set_yticklabels([x[0] for x in am_rows], fontsize=5.8)
    axA.invert_yaxis()
    axA.set_xlabel("Fine\u2013Gray sHR (95% CI)")
    axA.set_title("AMC-Korea sensitivity (n=231)", pad=6)

    # Panels b & c: Direction-specific DCA
    for idx_d, (key, title, tag) in enumerate([
        ("dca_curve_chcc_to_tcga_raw", "CHCC \u2192 TCGA DCA (n=223)", "b"),
        ("dca_curve_tcga_to_chcc_raw", "TCGA \u2192 CHCC DCA (n=159)", "c"),
    ]):
        ax = fig.add_subplot(gs[0, idx_d + 1])
        panel_tag(ax, tag, x=-0.24, y=1.12)
        dc = pr[key]
        t = [x["thr"] * 100 for x in dc]
        ax.axvspan(20, 40, color="#EEF2F7", alpha=0.85, zorder=0)
        ax.axvline(30, color=C_GRAY, lw=0.7, ls=":")
        ax.axhline(0, color=C_BLACK, lw=0.7)
        ax.plot(t, [x["all"] for x in dc], color=C_GRAY, lw=0.95, ls="--", label="Treat all")
        ax.plot(t, [x["base"] for x in dc], color=C_BLUE, lw=1.4, label="Baseline")
        ax.plot(t, [x["enh"] for x in dc], color=C_VERM, lw=1.35, ls="-.", label="+DNA panel")
        ax.set_xlim(10, 60)
        ax.set_ylim(-0.05, 0.42)
        ax.set_xlabel("Threshold probability (%)")
        if idx_d == 0:
            ax.set_ylabel("Competing-risk net benefit")
        ax.set_title(title, pad=6)
        ax.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.4)

    save_both(fig, "Figure_S3")


def main():
    L = json.loads((RES / "v32_stats_ledger.json").read_text(encoding="utf-8"))
    make_fig1(L)
    make_fig2(L)
    make_fig3(L)
    make_fig_s1(L)
    make_fig_s2(L)
    make_fig_s3(L)
    print("All 6 v3.2 figures generated successfully!")


if __name__ == "__main__":
    main()
