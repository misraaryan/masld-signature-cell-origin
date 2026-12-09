"""
09d_fig_replication_column.py - single-column (3.5 in x 3.3 in, fixed size, no tight bbox) version of the
replication figure in the Fig3 style. Reads saved results only (no re-analysis):
results/signature_source_composition.csv, signature_localisation_null.csv (discovery, 07),
replication_localisation_genes.csv, replication_localisation.csv (replication, 09b).
Output: results/paper_figures/Fig3_signature_sources_replication.(pdf|png)
Usage: python -I 09d_fig_replication_column.py <results_dir>
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1]
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
COL = {"Hepatocyte": "#E69F00", "Cholangiocyte": "#56B4E9", "Endothelial": "#009E73", "T/NK": "#CC79A7",
       "Kupffer/Macrophage": "#0072B2", "Stellate/Fibroblast": "#D55E00", "B/Plasma": "#7F7F7F"}
SHORT = {"Kupffer/Macrophage": "Kupffer/Mac.", "Stellate/Fibroblast": "Stellate/Fib."}
def slug(t): return t.replace("/", "_")

dcomp = pd.read_csv(os.path.join(RES, "signature_source_composition.csv"), index_col=0)
dnull = pd.read_csv(os.path.join(RES, "signature_localisation_null.csv")).set_index("signature")
rgen = pd.read_csv(os.path.join(RES, "replication_localisation_genes.csv"))
rcomp = pd.crosstab(rgen.signature, rgen.top_type).reindex(columns=TYPES, fill_value=0)
rnull = pd.read_csv(os.path.join(RES, "replication_localisation.csv"))
rnull = rnull[rnull.cohort.str.startswith("GSE244832")].set_index("signature")

def ptxt(p): return "p<0.001" if p <= 1.5e-4 else f"p={p:.2f}"
bars, labels, right, ypos, y = [], [], [], [], 0.0
for s, nm in (("Govaere2020", "Govaere"), ("Moylan2014", "Moylan"), ("Pantano2021", "Pantano")):
    for coh, c_, nt in (("Discovery", dcomp.loc[s, TYPES], dnull.loc[s]), ("Replication", rcomp.loc[s, TYPES], rnull.loc[s])):
        bars.append(c_ / c_.sum() * 100); ypos.append(y); y += 1.0
        labels.append(f"{nm} (n={int(c_.sum())})\n{coh}")
        right.append(f"{nt['obs_frac_chol_or_stellate']*100:.0f}%\n{ptxt(nt['p_chol_or_stellate'])}")
    y += 0.35
nm_ = []
for nt in (dnull, rnull):
    nm_.append(pd.Series({t: nt[f"null_mean_{slug(t)}"].mean() for t in TYPES}))
nmean = (nm_[0] / nm_[0].sum() + nm_[1] / nm_[1].sum()) / 2 * 100  # average of the two cohorts' nulls
bars.append(nmean); ypos.append(y); labels.append("Random\n(decile-matched)")
right.append(f"{nmean['Cholangiocyte'] + nmean['Stellate/Fibroblast']:.0f}%")
B = pd.DataFrame(bars, columns=TYPES)

fig = plt.figure(figsize=(3.5, 3.3))
ax = fig.add_axes([0.285, 0.205, 0.53, 0.745])
left = np.zeros(len(B))
for t in TYPES:
    ax.barh(ypos, B[t].values, left=left, color=COL[t], edgecolor="white", lw=0.4, height=0.78, label=SHORT.get(t, t))
    left += B[t].values
for yy, r in zip(ypos, right):
    ax.text(102, yy, r, va="center", ha="left", fontsize=6.5, linespacing=0.95)
ax.text(102, -0.85, "Chol.+Stel.", fontsize=6.5, ha="left", va="center", style="italic")
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=6.5, linespacing=0.95); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("Signature genes by top cell type (%)", fontsize=7, labelpad=1.5)
ax.tick_params(axis="y", length=0, pad=2); ax.tick_params(axis="x", length=2, pad=1.5)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=6.5,
           handlelength=0.9, handletextpad=0.35, columnspacing=0.7, borderaxespad=0.2)
OUT = os.path.join(RES, "paper_figures")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"Fig3_signature_sources_replication.{ext}"), dpi=300)
print("saved")
