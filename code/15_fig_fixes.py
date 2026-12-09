"""
15_fig_fixes.py - revision step 5: figure fixes and descriptive numbers.
(a) The 'Cycling' cluster of Fig. 2 (atlas cluster 8, 426 nuclei): detection of MKI67/TOP2A and lineage markers,
    patients contributing, and the lineage it most resembles (Spearman correlation of its pseudobulk log-CPM profile
    with each lineage's, over the 2,000 most variable genes across lineages). Downstream it was always excluded
    (not one of the 7 lineages). Fig. 2 is regenerated with the 7 downstream lineages labelled and the cycling nuclei
    drawn in light grey as 'Excluded (cycling, n = 426)'; B and plasma sub-clusters labelled at their own positions.
    Counts are read in row chunks (memory).
(b) Fig. 4 heatmap redrawn for print: 7.16 in wide, fonts >= 7 pt, signature blocks without per-gene labels except
    ~20 named genes (the genes discussed in the text: collagen/stellate genes, cholangiocyte genes, hepatocyte genes).
(c) Per-sample and per-patient nucleus counts (min/median/max), and the null shares under the specificity >= 0.4
    filter of 07b.
Outputs: results/revision/Fig2_atlas_umap_dotplot_rev.(pdf|png), Fig4_signature_heatmap_rev.(pdf|png),
cycling_cluster.csv, nuclei_per_sample_summary.csv, specificity_filter_null.csv
Usage: python -I 15_fig_fixes.py <results_dir>
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from revision_common import TYPES, ALLT, PROC, load_cache, slug

warnings.filterwarnings("ignore")
RES = sys.argv[1]; OUT = os.path.join(RES, "revision")
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
SC, DC = 3.5, 7.16
COL = {"Hepatocyte": "#E69F00", "Cholangiocyte": "#56B4E9", "Endothelial": "#009E73", "T/NK": "#CC79A7",
       "Kupffer/Macrophage": "#0072B2", "Stellate/Fibroblast": "#D55E00", "B/Plasma": "#7F7F7F", "Cycling": "#DDDDDD"}
SHORT = {"Kupffer/Macrophage": "Kupffer/Mac.", "Stellate/Fibroblast": "Stellate/Fib."}
SIGLAB = {"Govaere2020": "Govaere 2020", "Moylan2014": "Moylan 2014", "Pantano2021": "Pantano 2021"}
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("saved", name, flush=True)
def letter(ax, s, x=-0.12, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

# ---- data (marker columns only, row-chunked) -------------------------------------------------------------------
A = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r")
obs = A.obs[["sample", "patient_id", "disease_status", "cell_type", "cell_type_broad"]].copy()
umap = np.asarray(A.obsm["X_umap"]); names = A.obs_names.copy(); A.file.close(); del A
ct = obs.cell_type_broad.astype(str).values; fine = obs.cell_type.astype(str).values
MARK = [("Hepatocyte", ["ALB", "APOA1", "CYP2E1"]), ("Cholangiocyte", ["KRT7", "KRT19", "BICC1"]),
        ("Endothelial", ["PECAM1", "STAB2", "CLEC4G"]), ("T/NK", ["CD3E", "NKG7", "IL7R"]),
        ("Kupffer/Macrophage", ["CD163", "MARCO", "VSIG4"]), ("Stellate/Fibroblast", ["DCN", "COL1A1", "PDGFRB"]),
        ("B/Plasma", ["MS4A1", "JCHAIN"]), ("Cycling", ["MKI67", "TOP2A"])]
EXTRA = ["PTPRC", "EPCAM", "SOX9", "ACTA2", "CD68", "PCNA", "CENPF"]
q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"), backed="r"); assert (q.obs_names == names).all()
genes = [g for _, gs in MARK for g in gs]; allg = genes + EXTRA
vn = pd.Index(q.var_names); gidx = vn.get_indexer(allg)
lib = np.zeros(len(names)); Xm = np.zeros((len(names), len(allg)), np.float32)
for i in range(0, len(names), 10000):
    blk = sp.csr_matrix(q.X[i:i + 10000]); lib[i:i + 10000] = np.asarray(blk.sum(1)).ravel()
    Xm[i:i + 10000] = blk[:, gidx].toarray()
q.file.close(); lib[lib == 0] = 1
Xm = np.log1p(Xm / lib[:, None] * 1e4)
XM = pd.DataFrame(Xm, columns=allg)

# ---- (a) cycling cluster characterisation ---------------------------------------------------------------------
cyc = ct == "Cycling"
det = (XM[cyc] > 0).mean().round(3); det_other = (XM[~cyc] > 0).mean().round(3)
pat = obs.loc[cyc, "patient_id"].astype(str).value_counts()
d = load_cache(RES, "GSE202379"); C = d["C"].sum(0)                       # types x genes, all donors
cpm = np.log2(C / C.sum(1, keepdims=True) * 1e6 + 1); lin = cpm[:len(TYPES)]
hv = np.argsort(lin.var(0))[-2000:]
corr = {t: spearmanr(cpm[ALLT.index("Other"), hv], lin[i, hv])[0] for i, t in enumerate(TYPES)}
# nearest lineage per cycling nucleus in UMAP (k = 30 non-cycling neighbours)
from sklearn.neighbors import NearestNeighbors
nnb = NearestNeighbors(n_neighbors=30).fit(umap[~cyc]); _, ix = nnb.kneighbors(umap[cyc])
nb_lab = pd.Series(ct[~cyc][ix].ravel()).value_counts(normalize=True)
rows = [{"item": "nuclei", "value": int(cyc.sum())}, {"item": "fraction of atlas", "value": round(cyc.mean(), 5)},
        {"item": "patients contributing", "value": len(pat)}, {"item": "top patient share", "value": f"{pat.index[0]} {pat.iloc[0] / cyc.sum():.3f}"},
        {"item": "top 3 patients", "value": "; ".join(f"{p}:{n}" for p, n in pat.head(3).items())},
        {"item": "disease status of nuclei", "value": "; ".join(f"{k}:{v}" for k, v in obs.loc[cyc, "disease_status"].astype(str).value_counts().items())}]
rows += [{"item": f"detection {g} (cycling vs rest)", "value": f"{det[g]:.3f} vs {det_other[g]:.3f}"} for g in ["MKI67", "TOP2A", "PCNA", "CENPF", "ALB", "CYP2E1", "PECAM1", "STAB2", "PTPRC", "CD3E", "CD163", "KRT7", "DCN", "COL1A1", "ACTA2"]]
rows += [{"item": f"profile Spearman r with {t}", "value": round(corr[t], 3)} for t in TYPES]
rows += [{"item": f"UMAP-neighbour share {k}", "value": round(v, 3)} for k, v in nb_lab.items()]
rows += [{"item": "downstream handling", "value": "excluded from the 7 lineages in 05-07, 09b, 11-14 (kept only in 'Other' of the bulk total in 11)"}]
CY = pd.DataFrame(rows); CY.to_csv(os.path.join(OUT, "cycling_cluster.csv"), index=False)
print(CY.to_string(), flush=True)

# ---- Fig 2 (revised) ------------------------------------------------------------------------------------------
rows_dp = TYPES + ["Cycling"]
mean = np.array([XM.loc[ct == r, genes].mean(0).values for r in rows_dp]); frac = np.array([(XM.loc[ct == r, genes] > 0).mean(0).values for r in rows_dp])
scaled = (mean - mean.min(0)) / np.where(np.ptp(mean, 0) > 0, np.ptp(mean, 0), 1)
fig = plt.figure(figsize=(DC, 3.0))
ax = fig.add_axes([0.0, 0.02, 0.40, 0.92])
order = np.random.default_rng(0).permutation(len(ct)); order = np.concatenate([order[cyc[order]], order[~cyc[order]]])
ax.scatter(umap[order, 0], umap[order, 1], c=[COL[c] for c in ct[order]], s=0.15, lw=0, rasterized=True)
for t in TYPES:
    if t == "B/Plasma": continue
    m = ct == t; cx, cy = np.median(umap[m, 0]), np.median(umap[m, 1])
    ax.text(cx, cy, SHORT.get(t, t), fontsize=7, ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
for f_, lab_ in (("B cell", "B"), ("Plasma cell", "Plasma")):
    m = fine == f_
    if m.sum(): ax.text(np.median(umap[m, 0]), np.median(umap[m, 1]) + 0.9, lab_, fontsize=7, ha="center", va="bottom",
                        fontweight="bold", color="#555555")
m = cyc; ax.annotate(f"Excluded:\ncycling (n = {int(m.sum())})", xy=(np.median(umap[m, 0]), np.median(umap[m, 1])),
                     xytext=(np.median(umap[m, 0]) - 2.2, np.median(umap[m, 1]) + 2.6), fontsize=7, ha="center", va="bottom",
                     color="#555555", arrowprops=dict(arrowstyle="-", color="#888888", lw=0.5))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.text(0.0, 0.0, f"n = {len(ct):,} nuclei, 7 lineages", transform=ax.transAxes, fontsize=7, va="bottom")
letter(ax, "a", x=-0.02, y=0.98)
ax2 = fig.add_axes([0.50, 0.30, 0.43, 0.62])
xs, ys = np.meshgrid(np.arange(len(genes)), np.arange(len(rows_dp)))
sc_ = ax2.scatter(xs.ravel(), ys.ravel(), s=(frac.ravel() * 38) + 0.3, c=scaled.ravel(), cmap="Greys", vmin=0, vmax=1,
                  edgecolors="black", linewidths=0.2)
ax2.set_xticks(range(len(genes))); ax2.set_xticklabels(genes, rotation=90, fontsize=7, style="italic")
ax2.set_yticks(range(len(rows_dp))); ax2.set_yticklabels([SHORT.get(r, r) for r in TYPES] + ["Cycling (excl.)"], fontsize=7)
for tl, r in zip(ax2.get_yticklabels(), rows_dp): tl.set_color(COL[r] if r != "Cycling" else "#777777")
ax2.axhline(len(TYPES) - 0.5, color="#999999", lw=0.5, ls="--")
ax2.set_xlim(-0.6, len(genes) - 0.4); ax2.set_ylim(len(rows_dp) - 0.5, -0.5)
x0 = 0
for t, gs in MARK:
    ax2.add_patch(plt.Rectangle((x0 - 0.45, rows_dp.index(t) - 0.45), len(gs) - 0.1, 0.9, fill=False,
                                ec=COL[t] if t != "Cycling" else "#999999", lw=0.8)); x0 += len(gs)
ax2.tick_params(length=2); letter(ax2, "b", x=-0.33, y=1.0)
cax = fig.add_axes([0.945, 0.55, 0.012, 0.30]); cb = plt.colorbar(sc_, cax=cax); cb.set_label("Scaled mean", fontsize=7)
cb.ax.tick_params(labelsize=7, length=2)
for f in [0.25, 0.5, 1.0]:
    ax2.scatter([], [], s=f * 38 + 0.3, c="white", edgecolors="black", linewidths=0.3, label=f"{int(f*100)}%")
ax2.legend(title="% expressing", title_fontsize=7, fontsize=7, frameon=False, loc="upper left",
           bbox_to_anchor=(1.07, 0.38), handletextpad=0.2, labelspacing=0.5)
save(fig, "Fig2_atlas_umap_dotplot_rev")
del XM, Xm

# ---- (b) Fig 4 heatmap for print ------------------------------------------------------------------------------
loc = pd.read_csv(os.path.join(RES, "signature_localisation_genes.csv"))
NAMED = ["COL1A1", "CLIC6", "AKR1B10", "LUM", "EPCAM", "HTR2A", "VIM", "RGS4", "SCTR", "IL32", "LTBP2", "DCN", "SOX9",
         "COL1A2", "THBS2", "STMN2", "S100A4", "ITGBL1", "THY1", "COL3A1", "TYMS", "CD24"]   # priority order
mcols = [f"mean_{slug(t)}" for t in TYPES]; sigs = ["Govaere2020", "Moylan2014", "Pantano2021"]
blocks, glist, seps = [], [], []
for s in sigs:
    dd = loc[loc.signature == s].copy()
    dd["o"] = dd.top_type.map({t: i for i, t in enumerate(TYPES)}); dd = dd.sort_values(["o", "specificity"], ascending=[True, False])
    v = dd[mcols].values; z = (v - v.mean(1, keepdims=True)) / np.where(v.std(1, keepdims=True) > 0, v.std(1, keepdims=True), 1)
    blocks.append(z); glist += list(dd.gene); seps.append(len(glist))
H = np.vstack(blocks).T
fig, ax = plt.subplots(figsize=(DC, 2.3))
im = ax.imshow(H, cmap="RdBu_r", vmin=-2.3, vmax=2.3, aspect="auto", interpolation="nearest")
for x in seps[:-1]: ax.axvline(x - 0.5, color="black", lw=1.0)
start = 0
for s, e in zip(sigs, seps):
    ax.text((start + e - 1) / 2, -0.75, f"{SIGLAB[s]} (n = {e - start})", ha="center", va="bottom", fontsize=8, fontweight="bold"); start = e
shown, used = [], set()
for g in NAMED:   # each gene labelled once, columns >= 3 apart (legible at 7 pt)
    for i in [i for i, x in enumerate(glist) if x == g]:
        if g not in used and all(abs(i - j) >= 3 for j, _ in shown):
            shown.append((i, g)); used.add(g)
shown.sort()
ax.set_xticks([i for i, _ in shown]); ax.set_xticklabels([g for _, g in shown], rotation=90, fontsize=7, style="italic")
ax.set_yticks(range(len(TYPES))); ax.set_yticklabels([SHORT.get(t, t) for t in TYPES], fontsize=7)
for tl, t in zip(ax.get_yticklabels(), TYPES): tl.set_color(COL[t])
ax.tick_params(axis="x", length=2, pad=1); ax.tick_params(axis="y", length=1.5, pad=1)
cb = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label("Row-scaled mean (z)", fontsize=7); cb.ax.tick_params(labelsize=7)
save(fig, "Fig4_signature_heatmap_rev")
print("named genes shown:", len(shown), [g for _, g in shown], flush=True)

# ---- (c) nucleus counts and specificity-filter null ------------------------------------------------------------
ps = obs.groupby("sample", observed=True).size(); pp = obs.groupby("patient_id", observed=True).size()
st = ~obs.disease_status.isin(["Healthy control", "end stage"]); pps = obs[st].groupby("patient_id", observed=True).size()
rep = ad.read_h5ad(os.path.join(os.environ.get("GSE244832_PROC", "data/GSE244832/processed"), "gse244832_atlas.h5ad"), backed="r").obs
rs = rep.groupby("sample", observed=True).size()
NS = pd.DataFrame([{"set": "GSE202379 per sample (59)", "n": len(ps), "min": ps.min(), "median": ps.median(), "max": ps.max()},
                   {"set": "GSE202379 per patient (47)", "n": len(pp), "min": pp.min(), "median": pp.median(), "max": pp.max()},
                   {"set": "GSE202379 per staged patient (38)", "n": len(pps), "min": pps.min(), "median": pps.median(), "max": pps.max()},
                   {"set": "GSE244832 per sample/donor (18; capped at 3,000)", "n": len(rs), "min": rs.min(), "median": rs.median(), "max": rs.max()}])
NS.to_csv(os.path.join(OUT, "nuclei_per_sample_summary.csv"), index=False); print(NS.to_string(), flush=True)
R = pd.read_csv(os.path.join(RES, "signature_localisation_robustness.csv"))
SF = R[R.variant.str.startswith("C:")][["signature", "n_genes", "n_unassigned", "chol_stellate_share", "expected_share", "fold", "null_p", "genome_unassigned_frac"]]
SF.to_csv(os.path.join(OUT, "specificity_filter_null.csv"), index=False); print(SF.to_string(), flush=True)
