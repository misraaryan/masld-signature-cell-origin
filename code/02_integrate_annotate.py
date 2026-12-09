"""
02_integrate_annotate.py - normalisation, HVG, PCA, Harmony (sample), UMAP, Leiden,
marker-based cluster annotation for GSE202379.
Input: results/qc_filtered.h5ad (from 01_load_qc.py)
Outputs (results/): atlas.h5ad, umap_celltype.png, umap_disease.png, umap_sample.png,
umap_leiden.png, marker_dotplot.png, cluster_annotation.csv, cluster_top_markers.csv,
celltype_counts_per_patient.csv, celltype_pct_overall_by_disease.csv
Usage: python -I 02_integrate_annotate.py <results_dir>
"""
import sys, os, time, threading
import numpy as np, pandas as pd, scanpy as sc, harmonypy, psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 0
np.random.seed(SEED)
RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
os.makedirs(PROC, exist_ok=True)
sc.settings.figdir = RES; sc.settings.verbosity = 1
sc.settings.set_figure_params(dpi=150, dpi_save=300, frameon=False)

proc = psutil.Process(); PEAK = [0]
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.2)
threading.Thread(target=_watch, daemon=True).start()
def mem(tag): print(f"[mem] {tag}: rss={proc.memory_info().rss/1e9:.2f} GB peak={PEAK[0]/1e9:.2f} GB", flush=True)

adata = sc.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"))
print(adata); mem("loaded")

# ---- normalisation / HVG / PCA ----------------------------------------------------
# Memory note (8 GB laptop): the count matrix is ~2 GB per copy, so we do NOT keep a
# counts layer or .raw in memory. HVGs (seurat_v3) are computed on raw counts in X first,
# then X is normalised in place. Raw counts for the same nuclei (same order) stay in
# results/qc_filtered.h5ad.
# seurat_v3 loess can be numerically singular in very small samples (min 180 nuclei);
# widen the loess span only if needed and log the span used.
for span in (0.3, 0.5, 0.8, 1.0):
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", batch_key="sample", span=span)
        print(f"HVG seurat_v3 succeeded with loess span={span}"); break
    except ValueError as e:
        print(f"HVG span={span} failed: {e}")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
hv = adata[:, adata.var["highly_variable"]].copy()
sc.pp.scale(hv, max_value=10)
sc.tl.pca(hv, n_comps=50, random_state=SEED, svd_solver="arpack")
adata.obsm["X_pca"] = hv.obsm["X_pca"]; adata.uns["pca"] = hv.uns["pca"]
del hv; mem("after PCA")

# ---- Harmony (harmonypy 0.0.10) -------------------------------------------------------
ho = harmonypy.run_harmony(adata.obsm["X_pca"], adata.obs, "sample", random_state=SEED, max_iter_harmony=20)
Z = np.asarray(ho.Z_corr)
if Z.shape[0] != adata.n_obs:
    Z = Z.T
adata.obsm["X_pca_harmony"] = Z.astype(np.float32)
mem("after harmony")

sc.pp.neighbors(adata, use_rep="X_pca_harmony", n_neighbors=15, random_state=SEED)
sc.tl.umap(adata, random_state=SEED)
for r in (0.3, 0.5, 0.8):
    sc.tl.leiden(adata, resolution=r, key_added=f"leiden_{r}", random_state=SEED,
                 flavor="igraph", n_iterations=2, directed=False)
    print(f"leiden {r}: {adata.obs[f'leiden_{r}'].nunique()} clusters")
mem("after clustering")

# ---- marker-based annotation ---------------------------------------------------------
MARKERS = {
    "Hepatocyte": ["ALB", "APOA1", "CYP2E1", "CYP3A4"],
    "Cholangiocyte": ["KRT7", "KRT19", "EPCAM", "SOX9"],
    "Stellate/Fibroblast": ["DCN", "COL1A1", "PDGFRB", "RELN", "LUM"],
    "Endothelial": ["PECAM1", "VWF", "STAB2", "CLEC4G"],
    "Kupffer/Macrophage": ["CD68", "CD163", "MARCO", "VSIG4"],
    "T/NK": ["CD3E", "NKG7", "IL7R"],
    "B/Plasma": ["MS4A1", "CD79A", "JCHAIN"],
    "Smooth muscle": ["ACTA2", "MYH11"],
    "Cycling": ["MKI67"],
}
present = {k: [g for g in v if g in adata.var_names] for k, v in MARKERS.items()}
missing = {k: sorted(set(v) - set(present[k])) for k, v in MARKERS.items() if set(v) - set(present[k])}
print("missing markers:", missing)
score_cols = []
for ct, genes in present.items():
    col = "score_" + ct.replace("/", "_").replace(" ", "_")
    sc.tl.score_genes(adata, genes, score_name=col, use_raw=False, random_state=SEED)
    score_cols.append(col)

KEY = "leiden_0.5"
sc.tl.rank_genes_groups(adata, KEY, method="wilcoxon", use_raw=False, n_genes=50, pts=True)
top = pd.DataFrame({c: [adata.uns["rank_genes_groups"]["names"][i][c] for i in range(15)]
                    for c in adata.obs[KEY].cat.categories})
top.to_csv(os.path.join(RES, "cluster_top_markers.csv"), index=False)

cs = adata.obs.groupby(KEY, observed=True)[score_cols].mean()
z = (cs - cs.mean()) / cs.std(ddof=0)  # z across clusters per cell type
labels, rows = {}, []
X = adata
for cl in cs.index:
    srt = cs.loc[cl].sort_values(ascending=False)
    best, second = srt.index[0], srt.index[1]
    margin = srt.iloc[0] - srt.iloc[1]
    ct = best.replace("score_", "")
    # pct of nuclei in cluster expressing the best set's markers
    genes = present[[k for k in present if "score_" + k.replace("/", "_").replace(" ", "_") == best][0]]
    sub = X[adata.obs[KEY] == cl, genes].X
    pct = np.asarray((sub > 0).mean(axis=0)).ravel()
    ambiguous = (srt.iloc[0] <= 0.1) or (margin < 0.25 * abs(srt.iloc[0]))
    label = ct + (" (ambiguous)" if ambiguous else "")
    # cycling flag: if MKI67 set is a strong secondary signal, append
    labels[cl] = label
    rows.append({"cluster": cl, "n_nuclei": int((adata.obs[KEY] == cl).sum()), "label": label,
                 "best_set": ct, "best_score": round(srt.iloc[0], 3),
                 "second_set": second.replace("score_", ""), "second_score": round(srt.iloc[1], 3),
                 "marker_pct_expr": "; ".join(f"{g}:{p:.0%}" for g, p in zip(genes, pct)),
                 "top_DE_genes": ", ".join(top[cl].head(8))})
ann = pd.DataFrame(rows)
ann.to_csv(os.path.join(RES, "cluster_annotation.csv"), index=False)
print(ann.to_string())
adata.obs["cell_type"] = adata.obs[KEY].map(labels).astype("category")
adata.obs["cell_type_broad"] = adata.obs["cell_type"].str.replace(" (ambiguous)", "", regex=False).astype("category")

# ---- figures ---------------------------------------------------------------------------
sc.pl.umap(adata, color="cell_type", save="_celltype.png", show=False, legend_fontsize=7)
sc.pl.umap(adata, color="disease_status", save="_disease.png", show=False)
sc.pl.umap(adata, color="sample", save="_sample.png", show=False, legend_loc=None)
sc.pl.umap(adata, color=KEY, save="_leiden.png", show=False, legend_loc="on data", legend_fontsize=6)
sc.pl.dotplot(adata, present, groupby=KEY, use_raw=False, standard_scale="var", save="_markers.png", show=False)
for f in os.listdir(RES):  # scanpy prefixes names; tidy them
    if f.startswith("umap_") or f.startswith("dotplot_"):
        pass
if os.path.exists(os.path.join(RES, "dotplot__markers.png")):
    os.replace(os.path.join(RES, "dotplot__markers.png"), os.path.join(RES, "marker_dotplot.png"))

# ---- tables -------------------------------------------------------------------------------
ob = adata.obs
cnt = pd.crosstab([ob["patient_id"], ob["sample"], ob["disease_status"], ob["F_stage"]], ob["cell_type_broad"])
cnt["total"] = cnt.sum(axis=1)
cnt.to_csv(os.path.join(RES, "celltype_counts_per_patient.csv"))
pct = pd.concat({"overall": ob["cell_type_broad"].value_counts(normalize=True) * 100,
                 **{d: g["cell_type_broad"].value_counts(normalize=True) * 100
                    for d, g in ob.groupby("disease_status", observed=True)}}, axis=1).round(2)
pct.to_csv(os.path.join(RES, "celltype_pct_overall_by_disease.csv"))
print(pct.to_string())
# per-sample composition mean (more honest than pooled nuclei)
ps = pd.crosstab(ob["sample"], ob["cell_type_broad"], normalize="index") * 100
ps = ps.join(ob.groupby("sample", observed=True)["disease_status"].first())
ps.groupby("disease_status").mean().round(2).T.to_csv(os.path.join(RES, "celltype_pct_mean_per_sample_by_disease.csv"))
print(ps.groupby("disease_status").mean().round(2).T.to_string())

adata.write_h5ad(os.path.join(PROC, "atlas.h5ad"), compression="gzip")
mem("done"); print(f"FINAL atlas: {adata.n_obs} nuclei x {adata.n_vars} genes")
