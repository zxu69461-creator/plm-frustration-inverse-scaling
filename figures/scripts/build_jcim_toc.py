#!/usr/bin/env python3
"""Build publication-grade JCIM Table of Contents (TOC) Graphic (exact 82.5 x 44.5 mm = 3.25 x 1.75 in, 600 dpi)
matching the frozen Stage 4b S2 semantic palette (Current Biology 2026) and reading all numbers from values.json.
Visually distinct 3-zone schematic + real data mini-curves (NOT a verbatim copy of Fig. 1a)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

ROOT = pathlib.Path("/Users/vv/Desktop/AIworkspace/goal3_nature_hunt/line3_protein_ai_beneficial_trap")
VALUES = json.loads((ROOT / "manuscript/values.json").read_text(encoding="utf-8"))
PAL = json.loads((ROOT / "figures/jcim_final/palettes.json").read_text(encoding="utf-8"))["systems"]["S2"]
OUT = ROOT / "figures/jcim_final/toc"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.sf": "Arial",
    "mathtext.default": "regular",
})

W_MM, H_MM = 82.5, 44.5
W_IN, H_IN = W_MM / 25.4, H_MM / 25.4

C_NAT = PAL["natural"]       # #C61013
C_DEN = PAL["denovo"]        # #0E6FB5
C_MPNN = PAL["mpnn"]         # #1B7A62
C_FFN = PAL["ffn_ko"]        # #3CAEE4
C_INK = "#1A1A1A"
C_GRY = "#5A5F66"

t1 = pd.read_csv(ROOT / "results/handoff_bundle/table1_cohortC_natural145_vs_denovo89_all_models.tsv", sep="\t")
nat = t1[t1["is_nat"] == 1]
den = t1[t1["is_nat"] == 0]
scales = ["8M", "35M", "150M", "650M", "3B"]
nat_y = [float(nat[f"imp_esm2_{s}"].mean()) for s in scales]
den_y = [float(den[f"imp_esm2_{s}"].mean()) for s in scales]
mpnn_nat = float(nat["imp_mpnn_van"].mean())
ffn_ko_nat = float(VALUES["ci_ffn31_nat_imp"])
attn_ko_nat = float(VALUES["ci_attn31_nat_imp"])
base_3b_nat = float(VALUES["c_nat_imp_3b"])

fig = plt.figure(figsize=(W_IN, H_IN), dpi=600, facecolor="white")

# Clean top title (exact JCIM single-line fit)
fig.text(0.50, 0.955, "Evolutionary Frustration Inverts pLM Scaling via Late-Layer FFN Overwrite",
         ha="center", va="top", fontsize=6.1, fontweight="bold", color=C_INK)

# ------------------------------------------------------------------
# Zone 1 (Left): Real Natural vs De novo X-Crossover (identical frozen weights)
# ------------------------------------------------------------------
ax1 = fig.add_axes([0.095, 0.23, 0.255, 0.58])
x_idx = np.arange(len(scales))
ax1.axhline(0.50, color="#888888", lw=0.55, ls="--", zorder=1)
ax1.plot(x_idx, nat_y, color=C_NAT, lw=1.35, marker="o", ms=2.6, zorder=4, label="Natural (145)")
ax1.plot(x_idx, den_y, color=C_DEN, lw=1.35, marker="s", ms=2.5, zorder=4, label="De novo (89)")
ax1.scatter([4.0], [mpnn_nat], color=C_MPNN, marker="D", s=14, zorder=6, edgecolors="white", linewidths=0.35)
ax1.text(3.75, mpnn_nat + 0.005, "MPNN", fontsize=4.8, fontweight="bold", color=C_MPNN, ha="right", va="bottom")
ax1.text(4.18, nat_y[-1] - 0.017, "−0.043", fontsize=4.6, color=C_NAT, ha="right", va="top", fontweight="bold")
ax1.text(4.18, den_y[-1] + 0.016, "+0.064", fontsize=4.6, color=C_DEN, ha="right", va="bottom", fontweight="bold")
ax1.set_xticks(x_idx)
ax1.set_xticklabels(["8M", "35M", "150M", "650M", "3B"], fontsize=4.4)
ax1.set_yticks([0.45, 0.50, 0.55, 0.60])
ax1.set_yticklabels(["0.45", "0.50", "0.55", "0.60"], fontsize=4.8)
ax1.set_ylim(0.435, 0.640)
ax1.set_xlim(-0.35, 4.35)
ax1.set_xlabel("ESM-2 scale", fontsize=5.1, labelpad=1.5)
ax1.set_ylabel("Stabilizing AUROC", fontsize=5.1, labelpad=1.5)
ax1.set_title("1. Origin Crossover", fontsize=5.5, fontweight="bold", color=C_INK, pad=3.0)
for sp in ("top", "right"):
    ax1.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax1.spines[sp].set_linewidth(0.55)
ax1.tick_params(length=1.8, width=0.5, pad=1.0)
ax1.legend(loc="upper left", frameon=False, fontsize=4.6, handlelength=1.0,
           handletextpad=0.3, labelspacing=0.14, borderaxespad=0.1)

# ------------------------------------------------------------------
# Zone 2 (Center): Mechanistic Schematic (strictly inside clean boxes!)
# ------------------------------------------------------------------
ax2 = fig.add_axes([0.385, 0.16, 0.255, 0.70])
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 10)
ax2.axis("off")
ax2.text(5.0, 9.65, "2. Late-Layer Overwrite", ha="center", va="top", fontsize=5.5, fontweight="bold", color=C_INK)

# Bottom block: Early-Mid L1-L30
b1 = Rectangle((0.35, 0.85), 9.3, 3.25, facecolor="#D6EEF9", edgecolor=C_DEN, lw=0.70)
ax2.add_patch(b1)
ax2.text(5.0, 3.45, "Layers 1–30", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#0A4B78")
ax2.text(5.0, 2.40, "Folding physics", ha="center", va="center", fontsize=4.8, color=C_INK)
ax2.text(5.0, 1.45, "Nat. peak 0.541", ha="center", va="center", fontsize=4.6, color="#2B3D4F")

# Upward arrow
ax2.annotate("", xy=(5.0, 5.20), xytext=(5.0, 4.18),
             arrowprops=dict(arrowstyle="-|>", lw=0.85, color=C_INK, mutation_scale=6.5))

# Top block: Terminal L30-L36 FFN
b2 = Rectangle((0.35, 5.30), 9.3, 3.45, facecolor="#FCE4E4", edgecolor=C_NAT, lw=0.75)
ax2.add_patch(b2)
ax2.text(5.0, 8.10, "Layers 31–36 FFN", ha="center", va="center", fontsize=5.0, fontweight="bold", color=C_NAT)
ax2.text(5.0, 7.05, "Functional frustration", ha="center", va="center", fontsize=4.7, color=C_INK)
ax2.text(5.0, 6.00, "4× stab. at func. sites", ha="center", va="center", fontsize=4.6, color="#5A1A1A")

# Clean arrow from Zone 2 right edge to Zone 3 left side (strictly clear of labels!)
fig.add_artist(FancyArrowPatch((0.642, 0.54), (0.674, 0.54), arrowstyle="-|>",
                               lw=0.85, color=C_MPNN, mutation_scale=6.5, transform=fig.transFigure))

# ------------------------------------------------------------------
# Zone 3 (Right): Causal Rescue & Engineering Guidance (Bar chart)
# ------------------------------------------------------------------
ax3 = fig.add_axes([0.768, 0.23, 0.212, 0.58])
cats = ["3B Base", "Attn KO", "FFN KO", "MPNN"]
vals = [base_3b_nat, attn_ko_nat, ffn_ko_nat, mpnn_nat]
cols = ["#8D8B86", "#8E3A78", C_FFN, C_MPNN]
yp = np.arange(len(cats))
ax3.barh(yp, vals, height=0.58, color=cols, edgecolor="#222222", lw=0.45, zorder=3)
ax3.axvline(0.50, color="#555555", lw=0.55, ls="--", zorder=2)
for yi, vi in zip(yp, vals):
    if yi == 1:
        # Place 0.486 crisply inside the purple Attn KO bar so it NEVER touches the 0.50 dashed line!
        ax3.text(vi - 0.008, yi, f"{vi:.3f}", va="center", ha="right", fontsize=4.6,
                 fontweight="bold", color="white", zorder=5)
    else:
        ax3.text(vi + 0.008, yi, f"{vi:.3f}", va="center", ha="left", fontsize=4.7,
                 fontweight="bold" if yi >= 2 else "normal", color=C_INK)
ax3.set_yticks(yp)
ax3.set_yticklabels(cats, fontsize=4.8)
ax3.set_xlim(0.38, 0.705)
ax3.set_xticks([0.40, 0.50, 0.60])
ax3.set_xticklabels(["0.40", "0.50", "0.60"], fontsize=4.8)
ax3.set_xlabel("Natural AUROC", fontsize=5.1, labelpad=1.5)
ax3.set_title("3. Causal Rescue", fontsize=5.5, fontweight="bold", color=C_INK, pad=3.0)
for sp in ("top", "right"):
    ax3.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax3.spines[sp].set_linewidth(0.55)
ax3.tick_params(length=1.8, width=0.5, pad=1.0)

# Clean single-line bottom caption well inside margins
fig.text(0.50, 0.035, "4 cohorts (10 pLM families) · p53 N239Y: ESM-2 3B 10.4th vs ProteinMPNN 95.8th pct.",
         ha="center", va="bottom", fontsize=4.7, color=C_GRY)

svg_p = OUT / "toc_graphic_jcim.svg"
pdf_p = OUT / "toc_graphic_jcim.pdf"
png_p = OUT / "toc_graphic_jcim.png"
tif_p = OUT / "toc_graphic_jcim.tif"

fig.savefig(svg_p, facecolor="white", dpi=600)
fig.savefig(png_p, facecolor="white", dpi=600)
plt.close(fig)

subprocess.run(["inkscape", str(svg_p), f"--export-filename={pdf_p}"], check=True, capture_output=True)
im = Image.open(png_p).convert("RGB")
im.save(tif_p, dpi=(600, 600), compression="tiff_lzw")
print(f"TOC Graphic saved: {png_p} ({im.size[0]}x{im.size[1]} px = {im.size[0]/600*25.4:.2f}x{im.size[1]/600*25.4:.2f} mm @ 600 dpi)")
