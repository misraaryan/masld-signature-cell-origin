"""
04_composition.py - Comparison 1: patient-level cell-type composition vs fibrosis stage (GSE202379).
- Broad cell types (all hepatocyte subclusters merged; Cycling dropped, shares renormalised over
  the remaining 7 types). Sample shares are averaged per patient.
- Staged MASLD biopsy patients (not healthy control, not end stage; n=38): mild F0-2 vs advanced F3-4
  (Mann-Whitney U, two-sided, rank-biserial effect size) and trend over F0-F4 (Spearman rho).
  Benjamini-Hochberg FDR within each test family across the 7 cell types.
Outputs (results/): composition_patient_level.csv, composition_stats.csv,
  fig_composition_stacked.png, fig_composition_boxplots.png
Usage: python -I 04_composition.py <results_dir>
"""
import sys, os
import numpy as np, pandas as pd, anndata as ad
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]

obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[
    ["sample", "patient_id", "disease_status", "F_stage", "cell_type_broad"]].copy()
obs = obs[obs["cell_type_broad"].astype(str).isin(TYPES)]
samp = pd.crosstab(obs["sample"], obs["cell_type_broad"].astype(str))[TYPES]
samp = samp.div(samp.sum(axis=1), axis=0) * 100
sm = obs.groupby("sample", observed=True)[["patient_id", "disease_status", "F_stage"]].first()
samp = samp.join(sm)
pat = samp.groupby("patient_id")[TYPES].mean()
pm = samp.groupby("patient_id")[["disease_status", "F_stage"]].first()
pm["n_samples"] = samp.groupby("patient_id").size()
pat = pat.join(pm)

def group(r):
    if r.disease_status == "Healthy control": return "Healthy"
    if r.disease_status == "end stage": return "End-stage"
    f = r.F_stage
    return "F0-1" if f <= 1 else "F2" if f == 2 else "F3" if f == 3 else "F4/cirrhosis"
pat["group"] = pat.apply(group, axis=1)
staged = ~pat["disease_status"].isin(["Healthy control", "end stage"])
pat["staged_masld"] = staged
pat["fibrosis_class"] = np.where(staged, np.where(pat["F_stage"] >= 3, "advanced (F3-4)", "mild (F0-2)"), "")
pat.to_csv(os.path.join(RES, "composition_patient_level.csv"))
st = pat[staged]
print("patients per group:", pat["group"].value_counts().to_dict())
print("staged:", len(st), "mild:", (st.F_stage <= 2).sum(), "advanced:", (st.F_stage >= 3).sum())

rows = []
for t in TYPES:
    mild, adv = st.loc[st.F_stage <= 2, t], st.loc[st.F_stage >= 3, t]
    u, p = mannwhitneyu(adv, mild, alternative="two-sided")
    rbc = 2 * u / (len(adv) * len(mild)) - 1  # >0: higher in advanced
    rho, ps = spearmanr(st["F_stage"], st[t])
    rows.append({"cell_type": t, "median_mild": mild.median(), "median_advanced": adv.median(),
                 "mean_mild": mild.mean(), "mean_advanced": adv.mean(), "MWU_U": u,
                 "rank_biserial": rbc, "p_MWU": p, "spearman_rho_F0to4": rho, "p_spearman": ps})
stats = pd.DataFrame(rows)
stats["q_MWU_BH"] = multipletests(stats["p_MWU"], method="fdr_bh")[1]
stats["q_spearman_BH"] = multipletests(stats["p_spearman"], method="fdr_bh")[1]
stats = stats.round(4)
stats.to_csv(os.path.join(RES, "composition_stats.csv"), index=False)
print(stats.to_string())

# ---- stacked bar of mean share per group -------------------------------------------------
order = ["Healthy", "F0-1", "F2", "F3", "F4/cirrhosis", "End-stage"]
mean = pat.groupby("group")[TYPES].mean().reindex(order)
n = pat["group"].value_counts().reindex(order)
cols = ["#c7c7c7", "#e6550d", "#3182bd", "#31a354", "#756bb1", "#d62728", "#8c6d31"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
bottom = np.zeros(len(order))
for t, c in zip(TYPES, cols):
    ax.bar(range(len(order)), mean[t].values, bottom=bottom, color=c, label=t, width=0.75, edgecolor="white", lw=0.5)
    bottom += mean[t].values
ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{g}\n(n={n[g]})" for g in order], fontsize=8)
ax.set_ylabel("Mean share of nuclei per patient (%)"); ax.set_ylim(0, 100)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_composition_stacked.png"), dpi=300); plt.close(fig)

# ---- boxplots mild vs advanced -----------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(10, 5.2)); axes = axes.ravel()
rng = np.random.default_rng(0)
for ax, t in zip(axes, TYPES):
    d = [st.loc[st.F_stage <= 2, t].values, st.loc[st.F_stage >= 3, t].values]
    ax.boxplot(d, widths=0.55, showfliers=False, medianprops=dict(color="black"))
    for i, v in enumerate(d):
        ax.scatter(np.full(len(v), i + 1) + rng.uniform(-0.12, 0.12, len(v)), v, s=10,
                   color=["#4c72b0", "#c44e52"][i], alpha=0.8, zorder=3)
    r = stats.set_index("cell_type").loc[t]
    ax.set_title(f"{t}\np={r.p_MWU:.3g}, q={r.q_MWU_BH:.3g}", fontsize=8)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["F0-2", "F3-4"], fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("% of nuclei", fontsize=8); axes[4].set_ylabel("% of nuclei", fontsize=8)
axes[-1].axis("off")
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_composition_boxplots.png"), dpi=300); plt.close(fig)
print("done")
