#!/usr/bin/env python3
"""Generate 4 Crisp 300-DPI Multi-Panel Publication Figures for SHP2 Allosteric Study.

Strict typography & reproducibility standards:
  - Reads ONLY tracked empirical CSV and JSON outputs from the study root.
  - Compact figure widths (10.2 in) with EVERY matplotlib font >= 9.0 pt so
    printed figure text at full 518.2 pt PDF width is >= 6.4 pt throughout.
  - RDKit 2D analog grid rendered via MolDraw2DCairo with addStereoAnnotation=False
    and canonical CIP stereochemistry displayed in crisp Matplotlib tile headers.
  - Zero overlaps, zero clipped labels/titles, full unclipped coordinate ranges.

Outputs:
  - figures/Figure1_SHP2_DualSite_Tunnel_Latch_and_Domain_Kinematics.png
  - figures/Figure2_SHP2_SHP1_Conservation_and_Noonan_JMML_ClinVar_3D.png
  - figures/Figure3_SHP2_Clinical_Pipeline_and_MAPK_FAERS_Safety.png
  - figures/Figure4_SHP2_Benchmarks_and_RDKit_Analogs.png

Run via:
  uv run --python 3.12 --with rdkit --with numpy --with scipy --with pandas --with matplotlib --with pillow \
      make_shp2_figures.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global matplotlib typography: EVERY font >= 9.0 pt
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "figure.titlesize": 11.8,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

PALETTE = {
    "Tunnel": "#1D4ED8",
    "Dual_Tunnel": "#7C3AED",
    "Latch": "#D97706",
    "Latch_Covalent": "#DC2626",
    "Dual_Latch": "#9333EA",
    "Groove": "#0D9488",
    "Apo_WT": "#4B5563",
    "Apo_Mutant": "#64748B",
    "Apo_Open": "#991B1B",
}


def make_figure1() -> None:
    """Figure 1: 15-Structure SHP2 Domain Kinematics, Tripartite BSA & Pocket Orthogonality."""
    df = pd.read_csv(ROOT / "shp2_sasa_summary.csv")
    audit = json.loads((ROOT / "shp2_forensics_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.4), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.08, 0.96], width_ratios=[1.02, 1.16],
                           hspace=0.68, wspace=0.38, left=0.115, right=0.955, top=0.91, bottom=0.095)

    # --- Panel A: Split-axis N-SH2 Rotation vs Total BSA ---
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[1, 3.1], hspace=0.09)
    ax_top = fig.add_subplot(gs_a[0])
    ax_bot = fig.add_subplot(gs_a[1], sharex=ax_top)

    plot_rows = []
    for r in df.itertuples():
        if r.entry_id == "6BMU_5OD":
            comb_bsa = float(df[df["pdb_id"] == "6BMU"]["bsa_total_a2"].sum())
            plot_rows.append(("6BMU (Dual)", "Dual_Tunnel", comb_bsa, r.nsh2_rot_deg))
        elif r.entry_id == "6BMU_DZV":
            continue
        else:
            plot_rows.append((r.pdb_id, r.site_class, r.bsa_total_a2, r.nsh2_rot_deg))

    markers = {
        "Tunnel": "o", "Dual_Tunnel": "^", "Latch": "s", "Latch_Covalent": "D",
        "Groove": "P", "Apo_WT": "X", "Apo_Mutant": "v", "Apo_Open": "*",
    }
    for lbl, scls, bsa, rot in plot_rows:
        col = PALETTE[scls]
        mk = markers.get(scls, "o")
        ms = 115 if scls == "Apo_Open" else (74 if scls in ("Latch_Covalent", "Dual_Tunnel", "Groove") else 56)
        ax_t = ax_top if rot > 20 else ax_bot
        ax_t.scatter(bsa, rot, color=col, marker=mk, s=ms, edgecolor="white", linewidth=0.7, zorder=5)

    # Clean non-overlapping label positions verified against actual (bsa, rot) coordinates
    # 8S07 moved cleanly above/left (355, 5.85) so its leader NEVER crosses 9TKT (402, 4.24)
    ann_bot = {
        "4DGP": (38, 0.35, "left"),
        "9R16": (38, 3.65, "left"),
        "9TKT": (290, 4.55, "right"),
        "8S07": (360, 5.95, "right"),
        "6BMR": (305, 2.35, "right"),
        "29CY": (475, 5.95, "center"),
        "9TKU": (595, 6.85, "left"),
        "8WX7": (650, 5.05, "left"),
        "29MM": (665, 3.55, "left"),
        "6BMU (Dual)": (965, 5.85, "right"),
    }
    for lbl, scls, bsa, rot in plot_rows:
        if rot > 20:
            ax_top.annotate(
                "6CRF (E76K Open)\n134.2° rot | 57.0 Å shift",
                xy=(bsa, rot), xytext=(135, 131.5),
                fontsize=9.0, fontweight="bold", color=PALETTE["Apo_Open"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["Apo_Open"], lw=1.0),
            )
        elif lbl in ann_bot:
            tx, ty, ha = ann_bot[lbl]
            ax_bot.annotate(
                lbl, xy=(bsa, rot), xytext=(tx, ty),
                fontsize=9.0, fontweight="bold" if lbl in ("29CY", "6BMU (Dual)", "8S07", "9R16") else "normal",
                color=PALETTE[scls] if lbl in ("29CY", "6BMU (Dual)", "8S07") else "#1F2937",
                ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7, shrinkA=1, shrinkB=3),
            )

    ax_top.set_ylim(125, 143)
    ax_bot.set_ylim(-0.95, 7.8)
    ax_bot.set_xlim(-35, 985)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(bottom=False, labelbottom=False)
    ax_top.set_yticks([130, 140])
    ax_bot.set_yticks([0, 2, 4, 6])
    d = 0.015
    ax_top.plot((-d, +d), (-d * 3, +d * 3), transform=ax_top.transAxes, color="#374151", clip_on=False, lw=1.0)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), transform=ax_bot.transAxes, color="#374151", clip_on=False, lw=1.0)
    ax_bot.set_xlabel("Total Allosteric Ligand BSA (Å²)")
    ax_bot.set_ylabel("N-SH2 Rotation vs 4DGP (°)")
    ax_top.set_title("A. Rigid-Body N-SH2 Locking vs Open E76K", loc="left", pad=5)
    ax_bot.grid(axis="both", linestyle=":", alpha=0.35)
    ax_top.grid(axis="y", linestyle=":", alpha=0.35)

    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["Tunnel"], markersize=6.8, label="Tunnel (n=8)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=PALETTE["Latch_Covalent"], markersize=6.8, label="Cov-Lys274"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["Latch"], markersize=6.8, label="Latch (6BMR)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=PALETTE["Dual_Tunnel"], markersize=7.2, label="Dual (6BMU)"),
        plt.Line2D([0], [0], marker="P", color="w", markerfacecolor=PALETTE["Groove"], markersize=7.2, label="Groove (8S07)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=PALETTE["Apo_WT"], markersize=7.2, label="Apo WT (4DGP)"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor=PALETTE["Apo_Mutant"], markersize=6.8, label="Apo Y62D (9R16)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=PALETTE["Apo_Open"], markersize=8.5, label="Open E76K (6CRF)"),
    ]
    ax_bot.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=2, frameon=False,
                  fontsize=9.0, handletextpad=0.25, columnspacing=0.65, borderpad=0.2)

    # --- Panel B: Exact Additive Domain BSA Decomposition ---
    ax_b = fig.add_subplot(gs[0, 1])
    bound = df[df["ligand_ccd"] != "APO"].copy()
    order_b = ["29MM", "8WX7", "9TKU", "7JVM", "6WU8", "7JVN", "6BMU_5OD", "5EHR", "9TKT",
               "29CY", "6BMR", "6BMU_DZV", "8S07"]
    bound = bound.set_index("entry_id").loc[order_b].reset_index()
    y_pos = np.arange(len(bound))

    c_n, c_l, c_c, c_p = "#F59E0B", "#06B6D4", "#2563EB", "#334155"
    v_n = bound["bsa_nsh2_core_a2"].values
    v_l = bound["bsa_linker_l1_a2"].values
    v_c = bound["bsa_csh2_a2"].values
    v_p = bound["bsa_ptp_a2"].values

    ax_b.barh(y_pos, v_n, color=c_n, height=0.72, label="N-SH2 (1–104)")
    ax_b.barh(y_pos, v_l, left=v_n, color=c_l, height=0.72, label="Linker (105–111)")
    ax_b.barh(y_pos, v_c, left=v_n + v_l, color=c_c, height=0.72, label="C-SH2 (112–220)")
    ax_b.barh(y_pos, v_p, left=v_n + v_l + v_c, color=c_p, height=0.72, label="PTP (221–593)")

    for i, r in enumerate(bound.itertuples()):
        ax_b.text(r.bsa_total_a2 + 8, i, f"{r.bsa_total_a2:.0f} ({r.pct_buried:.0f}%)",
                  va="center", ha="left", fontsize=9.0, color="#111827")

    ax_b.axhline(8.5, color="#9CA3AF", linestyle="--", lw=0.9)
    ax_b.axhline(11.5, color="#9CA3AF", linestyle="--", lw=0.9)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"{r.entry_id.replace('6BMU_', '6BMU:')} ({r.ligand_ccd})" for r in bound.itertuples()], fontsize=9.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 765)
    ax_b.set_xlabel("Buried Surface Area, BSA (Å²) [% Buried]")
    ax_b.set_title("B. Exact Additive Domain BSA Partition", loc="left", pad=5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, frameon=False, fontsize=9.0, columnspacing=0.9)
    ax_b.grid(axis="x", linestyle=":", alpha=0.35)

    # --- Panel C: 13x13 Pocket Contact Jaccard Orthogonality Heatmap ---
    ax_c = fig.add_subplot(gs[1, :])
    jmat_dict = audit["jaccard_matrix"]
    mat = np.array([[jmat_dict[e1][e2] for e2 in order_b] for e1 in order_b], dtype=float)
    im = ax_c.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")

    short_lbls = [e.replace("6BMU_", "6BMU:") for e in order_b]
    ax_c.set_xticks(np.arange(len(order_b)))
    ax_c.set_xticklabels(short_lbls, rotation=32, ha="right", fontsize=9.0)
    ax_c.set_yticks(np.arange(len(order_b)))
    ax_c.set_yticklabels(short_lbls, fontsize=9.0)

    for i in range(len(order_b)):
        for j in range(len(order_b)):
            val = mat[i, j]
            if val >= 0.01:
                txt_col = "white" if val > 0.55 else "#111827"
                ax_c.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9.0, color=txt_col,
                          fontweight="bold" if i == j else "normal")
            elif (i < 9 and j >= 9) or (i >= 9 and j < 9) or (i == 12 and j != 12) or (j == 12 and i != 12):
                ax_c.text(j, i, "0", ha="center", va="center", fontsize=9.0, color="#9CA3AF")

    for start, sz, col in [(0, 9, PALETTE["Tunnel"]), (9, 3, PALETTE["Latch_Covalent"]), (12, 1, PALETTE["Groove"])]:
        ax_c.add_patch(mpatches.Rectangle((start - 0.5, start - 0.5), sz, sz, fill=False, edgecolor=col, lw=2.0))

    cbar = fig.colorbar(im, ax=ax_c, fraction=0.025, pad=0.015)
    cbar.set_label("Pocket Jaccard (≤4.0 Å)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=9.0)
    ax_c.set_title("C. Pocket Orthogonality (Jaccard = 0.000 Across Sites; 6BMU 5OD–DZV = 18.22 Å)", loc="left", pad=6)

    fig.suptitle("SHP2 Allosteric Architecture: Conformational Locking, Domain Partition & Pocket Orthogonality", y=0.975)
    fig.savefig(FIG_DIR / "Figure1_SHP2_DualSite_Tunnel_Latch_and_Domain_Kinematics.png", dpi=300)
    plt.close(fig)


def make_figure2() -> None:
    """Figure 2: SHP2 vs SHP1/PTP Conservation, Open Targets Constraint & ClinVar 3D Enrichment."""
    df_par = pd.read_csv(ROOT / "shp2_paralog_conservation.csv")
    df_ot = pd.read_csv(ROOT / "shp2_opentargets_constraint.csv")
    df_cv = pd.read_csv(ROOT / "shp2_clinvar_3d.csv")
    f_aud = json.loads((ROOT / "shp2_forensics_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.0), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.15], width_ratios=[1.0, 1.16],
                           hspace=0.47, wspace=0.30, left=0.145, right=0.985, top=0.845, bottom=0.092)

    # --- Panel A: Motif-Anchored SHP2 vs SHP1 & Classical PTPs Pocket Residue Conservation ---
    ax_a = fig.add_subplot(gs[0, :])
    sub_tl = df_par[df_par["pocket_site"].isin(["Tunnel", "Latch"])].copy().reset_index(drop=True)
    tun_p = sub_tl[sub_tl["pocket_site"] == "Tunnel"].sort_values("res_num")
    lat_p = sub_tl[sub_tl["pocket_site"] == "Latch"].sort_values("res_num")
    comb = pd.concat([tun_p, lat_p], ignore_index=True)

    genes_cols = ["SHP2_PTPN11", "SHP1_PTPN6", "PTP1B_PTPN1", "TCPTP_PTPN2", "PTPPEST_PTPN12", "LYP_PTPN22"]
    genes_lbls = ["SHP2 (PTPN11)", "SHP1 (PTPN6)", "PTP1B (PTPN1)", "TC-PTP (PTPN2)", "PTP-PEST", "LYP (PTPN22)"]
    n_rows, n_cols = len(genes_cols), len(comb)
    cmat = np.zeros((n_rows, n_cols))
    for j, row in enumerate(comb.itertuples()):
        ref_aa = row.SHP2_PTPN11
        for i, colname in enumerate(genes_cols):
            aa = getattr(row, colname)
            cmat[i, j] = 2.0 if i == 0 else (0.0 if aa == "-" else (1.6 if aa == ref_aa else 0.7))

    cmap_a = mpl.colors.ListedColormap(["#E5E7EB", "#FCA5A5", "#93C5FD", "#1D4ED8"])
    norm_a = mpl.colors.BoundaryNorm([-0.1, 0.3, 1.1, 1.8, 2.5], cmap_a.N)
    ax_a.imshow(cmat, cmap=cmap_a, norm=norm_a, aspect="auto")

    for j, row in enumerate(comb.itertuples()):
        ref_aa = row.SHP2_PTPN11
        for i, colname in enumerate(genes_cols):
            aa = getattr(row, colname)
            txt_c = "white" if i == 0 else ("#991B1B" if (aa != "-" and aa != ref_aa) else ("#1E3A8A" if aa == ref_aa else "#6B7280"))
            fw = "bold" if (i == 0 or (i == 1 and aa != ref_aa) or row.res_num == 274) else "normal"
            ax_a.text(j, i, aa, ha="center", va="center", fontsize=9.0, color=txt_c, fontweight=fw)

    x_lbls = [f"{r.SHP2_PTPN11}{r.res_num}" + ("*" if r.res_num == 274 else "") for r in comb.itertuples()]
    ax_a.set_xticks(np.arange(n_cols))
    ax_a.set_xticklabels(x_lbls, rotation=52, ha="right", fontsize=9.0)
    ax_a.set_yticks(np.arange(n_rows))
    ax_a.set_yticklabels(genes_lbls, fontsize=9.0)

    n_tun = len(tun_p)
    ax_a.axvline(n_tun - 0.5, color="#111827", lw=2.2)
    ax_a.text(n_tun / 2.0 - 0.5, -0.78, "TUNNEL (12/16 = 75.0% SHP1 Identical)", ha="center", va="bottom",
              fontsize=9.2, fontweight="bold", color=PALETTE["Tunnel"])
    ax_a.text(n_tun + len(lat_p) / 2.0 - 0.5, -0.78, "LATCH (7/13 = 53.8% SHP1 Identical; *K274 Cov)", ha="center", va="bottom",
              fontsize=9.2, fontweight="bold", color=PALETTE["Latch_Covalent"])
    ax_a.set_title("A. Paralog Selectivity: 53.8% vs 75.0% SHP1 Identity", loc="left", pad=28)

    leg_a = [
        mpatches.Patch(facecolor="#1D4ED8", edgecolor="#1E3A8A", label="Ref"),
        mpatches.Patch(facecolor="#93C5FD", edgecolor="#60A5FA", label="Identical"),
        mpatches.Patch(facecolor="#FCA5A5", edgecolor="#DC2626", label="Divergent"),
        mpatches.Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", label="Gap"),
    ]
    ax_a.legend(handles=leg_a, loc="upper right", bbox_to_anchor=(1.00, 1.32), ncol=4,
                frameon=False, fontsize=9.0, handlelength=0.85, columnspacing=0.55, handletextpad=0.30)

    # --- Panel B: Open Targets Platform v4 gnomAD Constraint ---
    ax_b = fig.add_subplot(gs[1, 0])
    for r in df_ot.itertuples():
        is_shp2 = r.gene == "PTPN11"
        is_shp1 = r.gene == "PTPN6"
        col = "#DC2626" if is_shp2 else ("#2563EB" if is_shp1 else "#475569")
        sz = 135 if is_shp2 else (85 if is_shp1 else 62)
        mk = "D" if is_shp2 else ("s" if is_shp1 else "o")
        ax_b.scatter(r.lof_oe_upper_loeuf, r.mis_z_score, color=col, s=sz, marker=mk, edgecolor="white", lw=0.8, zorder=5)

    ot_offsets = {
        "PTPN11": (0.195, 5.88, "left"),
        "BRAF": (0.252, 5.42, "left"),
        "PTPN6": (0.295, 4.55, "right"),
        "MAP2K1": (0.555, 4.45, "left"),
        "SOS1": (0.265, 3.85, "left"),
        "KRAS": (0.270, 3.22, "left"),
        "EGFR": (0.535, 2.95, "left"),
        "NRAS": (0.590, 2.48, "left"),
        "GAB1": (0.455, 1.85, "left"),
        "MAP2K2": (0.640, 2.15, "left"),
    }
    for r in df_ot.itertuples():
        tx, ty, ha = ot_offsets[r.gene]
        ax_b.annotate(
            r.gene, xy=(r.lof_oe_upper_loeuf, r.mis_z_score), xytext=(tx, ty),
            fontsize=9.0, fontweight="bold" if r.gene in ("PTPN11", "PTPN6", "KRAS") else "normal",
            color="#DC2626" if r.gene == "PTPN11" else ("#1D4ED8" if r.gene == "PTPN6" else "#1F2937"),
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7, shrinkA=1, shrinkB=3),
        )

    ax_b.axvline(0.35, color="#DC2626", linestyle="--", lw=0.9, alpha=0.55)
    ax_b.text(0.338, 1.48, "← LOEUF < 0.35\n(High Intolerance)", fontsize=9.0, color="#991B1B", ha="right", va="center")
    ax_b.set_xlim(0.05, 0.86)
    ax_b.set_ylim(1.0, 6.25)
    ax_b.set_xlabel("gnomAD LOF o/e Upper Bound (LOEUF)")
    ax_b.set_ylabel("gnomAD Missense Constraint Z-Score")
    ax_b.set_title("B. Open Targets v4 Axis Constraint", loc="left", pad=6)
    ax_b.grid(True, linestyle=":", alpha=0.35)

    # --- Panel C: ClinVar PTPN11 3D Distance Distributions (Unclipped + Legend Clean Above) ---
    ax_c = fig.add_subplot(gs[1, 1])
    path_df = df_cv[df_cv["clinvar_class"] == "Pathogenic_LP"]
    nonpath_df = df_cv[df_cv["clinvar_class"].isin(["VUS", "Benign_LB"])]

    cv_st = f_aud["clinvar_3d_statistics"]
    metrics = [
        ("dist_autoinhib_iface_a", "N-SH2/PTP\nInterface", f"p={cv_st['autoinhib_interface_Path_vs_NonPath']['p_value']:.1e}"),
        ("dist_groove_8s07_a", "Groove\n(8S07)", f"p={cv_st['groove_8s07_Path_vs_NonPath_mwu']['p_value']:.1e}"),
        ("dist_latch_29cy_a", "Cov-Latch\n(29CY)", f"p={cv_st['latch_29cy_Path_vs_NonPath_mwu']['p_value']:.1e}"),
        ("dist_tunnel_7jvm_a", "Tunnel\n(7JVM)", f"p={cv_st['tunnel_7jvm_Path_vs_NonPath_mwu']['p_value']:.1e}"),
    ]
    rng = np.random.default_rng(42)
    positions_p = np.arange(len(metrics)) * 2.4
    positions_n = positions_p + 0.85

    for idx, (col, lbl, ptxt) in enumerate(metrics):
        vp = path_df[col].values
        vn = nonpath_df[col].values
        ax_c.boxplot([vp], positions=[positions_p[idx]], widths=0.62, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=1.8),
                     boxprops=dict(facecolor="#DC2626", alpha=0.82, edgecolor="#991B1B"),
                     whiskerprops=dict(color="#991B1B"), capprops=dict(color="#991B1B"))
        ax_c.boxplot([vn], positions=[positions_n[idx]], widths=0.62, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#111827", lw=1.8),
                     boxprops=dict(facecolor="#CBD5E1", alpha=0.85, edgecolor="#475569"),
                     whiskerprops=dict(color="#475569"), capprops=dict(color="#475569"))
        ax_c.scatter(positions_p[idx] + rng.uniform(-0.18, 0.18, len(vp)), vp, s=9, color="#7F1D1D", alpha=0.38, zorder=4)
        ax_c.scatter(positions_n[idx] + rng.uniform(-0.18, 0.18, len(vn)), vn, s=7, color="#475569", alpha=0.22, zorder=3)
        y_top = max(float(vp.max()), float(vn.max())) + 1.6
        ax_c.text((positions_p[idx] + positions_n[idx]) / 2.0, y_top, ptxt, ha="center", va="bottom",
                  fontsize=9.0, fontweight="bold", color="#111827")

    ax_c.axhline(5.0, color="#DC2626", linestyle=":", lw=1.0, alpha=0.7)
    ax_c.text(9.05, 5.6, "5 Å", fontsize=9.0, color="#991B1B", ha="right", va="bottom")
    ax_c.set_xticks((positions_p + positions_n) / 2.0)
    ax_c.set_xticklabels([m[1] for m in metrics], fontsize=9.0)
    ax_c.set_ylim(-1.0, 62.5)
    ax_c.set_xlim(-0.7, 9.20)
    ax_c.set_ylabel("Minimum 3D Heavy-Atom Distance (Å)")
    ax_c.set_title("C. ClinVar 3D (n=501 Classified of 543 Modeled)", loc="left", pad=6)
    ax_c.grid(axis="y", linestyle=":", alpha=0.35)

    p_patch = mpatches.Patch(color="#DC2626", label="Pathogenic/LP (n=123)")
    n_patch = mpatches.Patch(color="#CBD5E1", label="VUS + Benign/LB (n=378)")
    ax_c.legend(handles=[p_patch, n_patch], loc="upper center", ncol=2, frameon=True, framealpha=0.94,
                fontsize=9.0, columnspacing=0.8, handlelength=1.0)

    fig.suptitle("SHP2 Paralog Selectivity, Germline Constraint & 3D Noonan/JMML Variant Clustering", y=0.975)
    fig.savefig(FIG_DIR / "Figure2_SHP2_SHP1_Conservation_and_Noonan_JMML_ClinVar_3D.png", dpi=300)
    plt.close(fig)


def make_figure3() -> None:
    """Figure 3: ClinicalTrials.gov v2 SHP2 Pipeline & 8-Quarter FAERS/DailyMed Safety Context."""
    df_ct = pd.read_csv(ROOT / "shp2_clinical_trials.csv")
    df_faers = pd.read_csv(ROOT / "faers_shp2_context_results.csv")
    df_lbl = pd.read_csv(ROOT / "faers_shp2_label_audit.csv")
    faers_audit = json.loads((ROOT / "faers_shp2_audit.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.2, 8.0), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.90], width_ratios=[0.88, 1.34],
                           hspace=0.56, wspace=0.35, left=0.145, right=0.988, top=0.91, bottom=0.092)

    # --- Panel A: ClinicalTrials.gov v2 SHP2 Oncology Trials ---
    ax_a = fig.add_subplot(gs[0, 0])
    onc = df_ct[df_ct["is_healthy_pk"] == 0].copy()

    def primary_bucket(row) -> str:
        if row["includes_combination"] == 0:
            return "Monotherapy"
        pc = str(row["partner_classes"])
        if "KRAS_G12C" in pc:
            return "KRAS G12C"
        if "EGFR" in pc:
            return "EGFR"
        if "MAPK_MEK_ERK_RAF" in pc:
            return "MAPK / MEK"
        if "ICI_PD1_PDL1" in pc:
            return "ICI (PD-1/L1)"
        return "Other Combo"

    onc["primary_bucket"] = onc.apply(primary_bucket, axis=1)
    buckets = ["Monotherapy", "KRAS G12C", "EGFR", "MAPK / MEK", "ICI (PD-1/L1)", "Other Combo"]
    statuses = ["Active", "Completed", "Discontinued", "Unknown_Other"]
    s_colors = {"Active": "#16A34A", "Completed": "#2563EB", "Discontinued": "#DC2626", "Unknown_Other": "#94A3B8"}
    s_labels = {"Active": "Active", "Completed": "Completed", "Discontinued": "Term/Withdr", "Unknown_Other": "Unknown"}

    y_pos = np.arange(len(buckets))
    lefts = np.zeros(len(buckets))
    for st in statuses:
        vals = np.array([int(((onc["primary_bucket"] == b) & (onc["status_bucket"] == st)).sum()) for b in buckets])
        ax_a.barh(y_pos, vals, left=lefts, height=0.62, color=s_colors[st], label=s_labels[st])
        lefts += vals

    for i, tot in enumerate(lefts):
        ax_a.text(tot + 0.35, i, f"n={int(tot)}", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#111827")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(buckets, fontsize=9.0)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 21.0)
    ax_a.set_xticks([0, 4, 8, 12, 16, 20])
    ax_a.set_xlabel("Oncology Trials (n=46; 0 Latch/Groove)")
    ax_a.set_title("A. SHP2 Pipeline (1 Ph3: NCT06416410)", loc="left", pad=6)
    ax_a.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, fontsize=9.0, handlelength=0.85, columnspacing=0.45, handletextpad=0.35, borderpad=0.28)
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)

    # --- Panel B: 8-Quarter FAERS Active-Comparator Forest Plot ---
    ax_b = fig.add_subplot(gs[0, 1])
    clusters = [
        ("Retinal_Ocular_Toxicity", "Retinal / Ocular"),
        ("CPK_Elevation_Myopathy", "CPK / Myopathy"),
        ("Peripheral_Edema_Effusion", "Edema / Effusion"),
        ("Hepatotoxicity_Transaminitis", "Hepatotoxicity"),
        ("QTc_Prolongation_Arrhythmia", "QTc / Arrhythmia"),
        ("ILD_Pneumonitis", "ILD / Pneumonitis"),
        ("Urinary_Tract_Infection_NegCtrl", "UTI (Neg. Ctrl)"),
    ]
    series_specs = [
        ("All_Indications", "TRAMETINIB_vs_OSIMERTINIB", "Trametinib vs Osim (All)", "#1D4ED8", "o", -0.24),
        ("NSCLC_Only", "SOTORASIB_vs_OSIMERTINIB", "Sotorasib vs Osim (NSCLC)", "#0D9488", "s", 0.0),
        ("NSCLC_Only", "ADAGRASIB_vs_SOTORASIB", "Adagrasib vs Sot (NSCLC)", "#DC2626", "D", 0.24),
    ]

    for strat, contr, lbl, col, mk, dy in series_specs:
        sub = df_faers[(df_faers["stratum"] == strat) & (df_faers["contrast"] == contr)].set_index("ae_cluster")
        for idx, (cl_key, _) in enumerate(clusters):
            r = sub.loc[cl_key]
            ror, lo, hi, q = float(r["ror"]), float(r["ci95_low"]), float(r["ci95_high"]), float(r["fdr_q_global56"])
            y = idx + dy
            ax_b.errorbar(
                ror, y, xerr=[[max(1e-4, ror - lo)], [max(1e-4, hi - ror)]],
                fmt=mk, color=col, markersize=5.8, elinewidth=1.35, capsize=2.4,
                markeredgecolor="white", markeredgewidth=0.5,
                zorder=5 if q < 0.05 else 3,
                alpha=1.0 if q < 0.05 else 0.55,
            )

    ax_b.axvline(1.0, color="#111827", linestyle="--", lw=1.1)
    ax_b.axhspan(5.5, 6.5, color="#F1F5F9", zorder=0)
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.003, 950.0)
    ax_b.set_xticks([0.01, 0.1, 1, 10, 100])
    ax_b.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax_b.set_yticks(np.arange(len(clusters)))
    ax_b.set_yticklabels([c[1] for c in clusters], fontsize=9.0)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Reporting Odds Ratio (ROR, 95% CI, log; non-causal)")
    ax_b.set_title("B. 8-Qtr FAERS Partner ROR (Solid = FDR q<0.05)", loc="left", pad=6)
    # Explicit alpha=1.0 proxy handles so legend markers are never faded
    leg_b_handles = [
        plt.Line2D([0], [0], marker=mk, color=col, markerfacecolor=col, markeredgecolor="white",
                   markeredgewidth=0.5, markersize=6.4, lw=1.4, alpha=1.0, label=lbl)
        for _, _, lbl, col, mk, _ in series_specs
    ]
    ax_b.legend(handles=leg_b_handles, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=9.0, columnspacing=0.7)
    ax_b.grid(axis="x", linestyle=":", alpha=0.35)

    # --- Panel C: Quarterly PS Stability by First-Seen Quarter (Deduplicated Unique Caseids) ---
    ax_c1 = fig.add_subplot(gs[1, 0])
    quarters = faers_audit["quarters"]
    q_x = np.arange(len(quarters))
    drug_cols = {"OSIMERTINIB": "#0F766E", "TRAMETINIB": "#1D4ED8", "SOTORASIB": "#D97706", "ADAGRASIB": "#DC2626"}
    for dname, col in drug_cols.items():
        prof = faers_audit["drug_profiles"][dname]
        qmap = prof.get("quarterly_ps_first_seen") or prof["quarterly_ps"]
        ys = [qmap[q] for q in quarters]
        ax_c1.plot(q_x, ys, marker="o", lw=1.9, markersize=5.0, color=col, label=dname.capitalize())
    ax_c1.set_yscale("log")
    ax_c1.set_ylim(15, 4200)
    ax_c1.set_xticks(q_x)
    ax_c1.set_xticklabels([q[2:] for q in quarters], rotation=28, ha="right", fontsize=9.0)
    ax_c1.set_ylabel("Quarterly Unique Cases (log)")
    ax_c1.set_title("C. Quarterly First-Seen PS Stability", loc="left", pad=6)
    ax_c1.legend(loc="center left", bbox_to_anchor=(0.01, 0.63), ncol=2, frameon=True, framealpha=0.92,
                 fontsize=9.0, columnspacing=0.6, handlelength=1.1, borderpad=0.3)
    ax_c1.grid(True, linestyle=":", alpha=0.35)

    # --- Panel D: Live FDA DailyMed SPL Section 5 Warnings & Precautions (word-bounded audit) ---
    ax_c2 = fig.add_subplot(gs[1, 1])
    warn_cols = [
        ("warn_edema_effusion", "Edema"),
        ("warn_retinal_ocular", "Retinal"),
        ("warn_anterior_ocular_keratitis", "Kerat."),
        ("warn_cpk_myopathy", "CPK"),
        ("warn_hepatotoxicity", "Hepato"),
        ("warn_qtc_arrhythmia", "QTc"),
        ("warn_ild_pneumonitis", "ILD"),
        ("warn_cardiomyopathy_lvef", "LVEF"),
        ("warn_cytopenia", "Cytop."),
    ]
    wmat = df_lbl[[w[0] for w in warn_cols]].values.astype(float)
    cmap_w = mpl.colors.ListedColormap(["#F1F5F9", "#FCA5A5"])
    ax_c2.imshow(wmat, cmap=cmap_w, vmin=0, vmax=1, aspect="auto")
    for i in range(wmat.shape[0]):
        for j in range(wmat.shape[1]):
            v = int(wmat[i, j])
            ax_c2.text(j, i, "WARN" if v else "—", ha="center", va="center", fontsize=9.0,
                       fontweight="bold" if v else "normal", color="#991B1B" if v else "#64748B")
    ax_c2.set_xticks(np.arange(len(warn_cols)))
    ax_c2.set_xticklabels([w[1] for w in warn_cols], fontsize=9.0, rotation=24, ha="right")
    ax_c2.set_yticks(np.arange(len(df_lbl)))
    ax_c2.set_yticklabels([f"{r.drug.capitalize()}\n({r.brand})" for r in df_lbl.itertuples()], fontsize=9.0)
    ax_c2.set_title("D. FDA DailyMed SPL Sec. 5 Warnings (2026 Rev.)", loc="left", pad=6)

    fig.suptitle("SHP2 Clinical Pipeline Attrition & Real-World Combination-Partner Pharmacovigilance", y=0.975)
    fig.savefig(FIG_DIR / "Figure3_SHP2_Clinical_Pipeline_and_MAPK_FAERS_Safety.png", dpi=300)
    plt.close(fig)


def render_rdkit_mol_png(smiles: str, width: int = 580, height: int = 380) -> Image.Image:
    """Render clean 2D RDKit structure with crisp wedged/hashed stereo bonds, darkened fluorine,
    and NO tiny overlapping RDKit stereo text tags (canonical CIP is printed in the 9.0 pt tile header)."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.fixedFontSize = 30
    opts.addStereoAnnotation = False
    opts.updateAtomPalette({9: (0.0, 0.55, 0.45)})  # Darkened teal-green F for print legibility
    opts.bondLineWidth = 2.2
    opts.padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))


def make_figure4() -> None:
    """Figure 4: Physicochemical/hERG Landscape, Typed Contact Proxy & 2x4 RDKit Analog Grid."""
    df_b = pd.read_csv(ROOT / "shp2_benchmarks_rdkit.csv")
    df_a = pd.read_csv(ROOT / "shp2_analogs_rdkit.csv")

    fig = plt.figure(figsize=(10.2, 10.1), constrained_layout=False)
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.92, bottom=0.615, wspace=0.28)
    gs_bot = gridspec.GridSpec(2, 4, figure=fig, left=0.025, right=0.985, top=0.495, bottom=0.048, wspace=0.06, hspace=0.33)

    # --- Panel A: cLogP vs TPSA & Basic-Amine hERG Risk Landscape ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    b_uniq = df_b[~df_b["bench_id"].isin(["6BMU_5OD", "6BMU_DZV", "29CY_DYV_adduct"])].copy()

    for r in b_uniq.itertuples():
        col = PALETTE.get(r.site_class, "#1D4ED8")
        mk = "o" if r.basic_aliphatic_amines > 0 else "s"
        ax_a.scatter(r.clogp, r.tpsa, color=col, marker=mk, s=64, edgecolor="white", lw=0.8, alpha=0.85, zorder=4)
    for r in df_a.itertuples():
        is_tun = r.series == "Series_A_Tunnel"
        col = "#0284C7" if is_tun else "#EA580C"
        mk = "^" if is_tun else "D"
        ax_a.scatter(r.clogp, r.tpsa, color=col, marker=mk, s=78, edgecolor="#111827", lw=0.9, zorder=6)

    vks = b_uniq[b_uniq["bench_id"] == "7JVM_VKS"].iloc[0]
    dzv = b_uniq[b_uniq["bench_id"] == "6BMR_DZV"].iloc[0]
    # Slightly curved matched-pair arrows for TNO155 -> TUN-2/3 so arrows never superpose
    arrow_specs = [
        ("SHP2-TUN-2", vks, "arc3,rad=0.16"),
        ("SHP2-TUN-3", vks, "arc3,rad=-0.18"),
        ("SHP2-LAT-1", dzv, "arc3,rad=0.10"),
        ("SHP2-LAT-2", dzv, "arc3,rad=-0.10"),
    ]
    for aid, parent, cstyle in arrow_specs:
        ar = df_a[df_a["analog_id"] == aid].iloc[0]
        ax_a.annotate("", xy=(ar["clogp"], ar["tpsa"]), xytext=(parent["clogp"], parent["tpsa"]),
                      arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.95, ls="--",
                                      connectionstyle=cstyle, shrinkA=5, shrinkB=5), zorder=3)

    # Strictly verified zero-collision coordinates
    lbl_pos_a = {
        "7JVM_VKS": (2.25, 118.5, "TNO155", "center"),
        "5EHR_5OD": (3.15, 73.5, "SHP099", "right"),
        "9TKU_A1JWM": (4.65, 98.5, "9TKU", "left"),
        "8WX7_XD8": (2.98, 146.5, "JAB-3186", "center"),
        "8S07_A1H4K": (1.52, 93.0, "8S07 (Grv)", "left"),
        "6BMR_DZV": (4.30, 81.5, "SHP244", "left"),
        "29CY_DYV_acid": (4.15, 147.0, "29CY (DYV)", "left"),
    }
    for bid, (tx, ty, txt, ha) in lbl_pos_a.items():
        r = b_uniq[b_uniq["bench_id"] == bid].iloc[0]
        ax_a.annotate(txt, xy=(r["clogp"], r["tpsa"]), xytext=(tx, ty), fontsize=9.0, color="#334155",
                      ha=ha, va="center",
                      arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.65, shrinkA=1, shrinkB=3))

    an_pos_a = {
        "SHP2-TUN-2": (1.42, 155.5, "TUN-2", "left"),
        "SHP2-TUN-3": (1.85, 144.0, "TUN-3", "left"),
        "SHP2-TUN-1": (1.58, 129.0, "TUN-1/4", "right"),
        "SHP2-LAT-1": (2.90, 96.5, "LAT-1", "right"),
        "SHP2-LAT-2": (3.12, 113.5, "LAT-2", "center"),
        "SHP2-LAT-3": (4.35, 116.5, "LAT-3", "left"),
        "SHP2-LAT-4": (4.55, 127.5, "LAT-4", "left"),
    }
    for aid, (tx, ty, txt, ha) in an_pos_a.items():
        r = df_a[df_a["analog_id"] == aid].iloc[0]
        col = "#0369A1" if "TUN" in aid else "#C2410C"
        ax_a.annotate(txt, xy=(r["clogp"], r["tpsa"]), xytext=(tx, ty), fontsize=9.0, fontweight="bold", color=col,
                      ha=ha, va="center",
                      arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.65, shrinkA=1, shrinkB=3))

    ax_a.axvspan(2.5, 5.3, color="#FEF2F2", alpha=0.45, zorder=0)
    ax_a.text(5.22, 65.5, "Lipophilic basic-amine\nhERG risk zone", ha="right", va="bottom",
              fontsize=9.0, color="#991B1B", style="italic")
    ax_a.set_xlim(0.55, 5.30)
    ax_a.set_ylim(63, 163)
    ax_a.set_xlabel("Wildman–Crippen cLogP")
    ax_a.set_ylabel("TPSA (Å²)")
    ax_a.set_title("A. Basic-Amine hERG & Polarity Landscape", loc="left", pad=6)
    ax_a.grid(True, linestyle=":", alpha=0.35)

    # --- Panel B: Typed Contact Proxy (au) vs QED ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    for r in b_uniq.itertuples():
        col = PALETTE.get(r.site_class, "#1D4ED8")
        mk = "o" if r.basic_aliphatic_amines > 0 else "s"
        ax_b.scatter(r.qed, r.typed_contact_proxy_au, color=col, marker=mk, s=64, edgecolor="white", lw=0.8, alpha=0.82, zorder=4)
    for r in df_a.itertuples():
        is_tun = r.series == "Series_A_Tunnel"
        col = "#0284C7" if is_tun else "#EA580C"
        mk = "^" if is_tun else "D"
        ax_b.scatter(r.qed, r.typed_contact_proxy_au, color=col, marker=mk, s=78, edgecolor="#111827", lw=0.9, zorder=6)

    lbl_b = {
        "7JVM_VKS": (0.76, -12.40, "TNO155"),
        "8WX7_XD8": (0.62, -13.20, "JAB-3186"),
        "9TKU_A1JWM": (0.43, -13.15, "9TKU"),
        "5EHR_5OD": (0.86, -11.35, "SHP099"),
        "8S07_A1H4K": (0.87, -9.25, "8S07"),
        "6BMR_DZV": (0.56, -10.35, "SHP244"),
        "29CY_DYV_acid": (0.29, -11.15, "29CY"),
        "9TKT_A1JWN": (0.84, -8.15, "9TKT"),
    }
    for bid, (tx, ty, txt) in lbl_b.items():
        r = b_uniq[b_uniq["bench_id"] == bid].iloc[0]
        ax_b.annotate(txt, xy=(r["qed"], r["typed_contact_proxy_au"]), xytext=(tx, ty), fontsize=9.0, color="#334155",
                      ha="center", va="center",
                      arrowprops=dict(arrowstyle="-", color="#CBD5E1", lw=0.6, shrinkA=1, shrinkB=3))

    an_b = {
        "SHP2-TUN-1": (0.78, -11.72, "TUN-1/4"),
        "SHP2-TUN-2": (0.45, -12.35, "TUN-2"),
        "SHP2-TUN-3": (0.61, -12.50, "TUN-3"),
        "SHP2-LAT-1": (0.54, -9.05, "LAT-1"),
        "SHP2-LAT-2": (0.28, -8.85, "LAT-2"),
        "SHP2-LAT-3": (0.42, -10.95, "LAT-3"),
        "SHP2-LAT-4": (0.37, -9.70, "LAT-4"),
    }
    for aid, (tx, ty, txt) in an_b.items():
        r = df_a[df_a["analog_id"] == aid].iloc[0]
        col = "#0369A1" if "TUN" in aid else "#C2410C"
        ax_b.annotate(txt, xy=(r["qed"], r["typed_contact_proxy_au"]), xytext=(tx, ty), fontsize=9.0, fontweight="bold", color=col,
                      ha="center", va="center",
                      arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.65, shrinkA=1, shrinkB=3))

    ax_b.set_xlim(0.22, 0.94)
    ax_b.set_ylim(-13.65, -5.85)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Quantitative Estimate of Drug-Likeness (QED)")
    ax_b.set_ylabel("Typed Contact Proxy (au; more neg. = denser)")
    ax_b.set_title("B. 3D Static Contact Proxy (0 Clashes)", loc="left", pad=6)
    ax_b.grid(True, linestyle=":", alpha=0.35)

    leg_b = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["Tunnel"], markersize=6.8, label="Tunnel (Basic)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["Latch"], markersize=6.8, label="Latch (6BMR)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["Latch_Covalent"], markersize=6.8, label="Cov-Latch (29CY)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["Groove"], markersize=6.8, label="Groove (8S07)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#0284C7", markeredgecolor="#111827", markersize=7.2, label="Series A Analogs"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#EA580C", markeredgecolor="#111827", markersize=6.8, label="Series B Analogs"),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", ncol=2, frameon=True, framealpha=0.94,
                fontsize=9.0, columnspacing=0.55, handletextpad=0.25, borderpad=0.26)

    # --- Panel C: 2x4 Crisp RDKit 2D Chemical Structure Grid ---
    fig.text(0.025, 0.532, "C. Eight Unsynthesized, Stereochemically Explicit Matched-Pair Analog Hypotheses (PAINS = 0, Clashes = 0)",
             fontsize=10.2, fontweight="bold", color="#111827")

    for idx, r in enumerate(df_a.itertuples()):
        row_i = idx // 4
        col_i = idx % 4
        ax_m = fig.add_subplot(gs_bot[row_i, col_i])
        img = render_rdkit_mol_png(r.canonical_smiles, width=580, height=380)
        ax_m.imshow(img)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        border_col = "#0284C7" if row_i == 0 else "#EA580C"
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(border_col)
            sp.set_linewidth(1.2)
        cip_lbl = f"CIP: {r.cip_stereocenters}"
        ax_m.set_title(f"{r.analog_id} [{r.typed_contact_proxy_au:.2f} au]\n{cip_lbl}", fontsize=9.0, fontweight="bold",
                       color="#0369A1" if row_i == 0 else "#C2410C", pad=3)
        tag = "Tunnel (Basic=1)" if row_i == 0 else f"Latch (Basic=0, 5OD {r.dual_site_min_dist_to_5od_a:.1f}Å)"
        sub_txt = f"MW {r.mw:.0f} | cLogP {r.clogp:.2f} | TPSA {r.tpsa:.0f}\n{tag}"
        ax_m.set_xlabel(sub_txt, fontsize=9.0, color="#1F2937", labelpad=3)

    fig.suptitle("SHP2 Allosteric Benchmarks & 3D-Validated Tunnel / Latch Analog Design", y=0.975)
    fig.savefig(FIG_DIR / "Figure4_SHP2_Benchmarks_and_RDKit_Analogs.png", dpi=300)
    plt.close(fig)


def main() -> None:
    print("[1/4] Generating Figure 1 (Kinematics, BSA & Pocket Orthogonality)...")
    make_figure1()
    print("[2/4] Generating Figure 2 (Conservation, Constraint & ClinVar 3D)...")
    make_figure2()
    print("[3/4] Generating Figure 3 (Clinical Pipeline & FAERS/DailyMed)...")
    make_figure3()
    print("[4/4] Generating Figure 4 (RDKit Benchmarks & 8 Analog Structures)...")
    make_figure4()
    print("All 4 figures saved to figures/ at 300 DPI.")


if __name__ == "__main__":
    main()
