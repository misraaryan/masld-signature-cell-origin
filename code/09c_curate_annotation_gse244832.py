"""
09c_curate_annotation_gse244832.py - curated broad labels for the GSE244832 atlas (09; leiden_0.5), the analogue
of 03 for the discovery atlas. Why: as in GSE202379, ambient hepatocyte RNA (ALB detected in 78-98% of nuclei of
every cluster) makes the 02-style score rule call almost every cluster 'Hepatocyte'. Labels are set from marker
detection (% of nuclei with >0 counts) and Wilcoxon top genes checked in the atlas:
  0  STAB2 70%, RELN 63%, PECAM1 30%; LDB2, PTPRB, DNASE1L3, FLT1          -> Endothelial (LSEC)
  1  ALB 94%, CYP2E1 79%; C3, ASGR1, MLXIPL, HPN                          -> Hepatocyte
  2  ALB 97%; HAL, SLC7A2, C9, ALDH1A2 (periportal-like)                 -> Hepatocyte
  3  ALB 98%, CYP2E1 95%; ADH4, SULT2A1 (pericentral-like)               -> Hepatocyte
  4  MKI67 24%; CENPP, HELLS, ATAD2, EZH2                                 -> Cycling (not a lineage; excluded)
  5  ALB 93%; DTNA, HKDC1, SQSTM1, KLF6 (stressed)                       -> Hepatocyte
  6  ALB 96%; mitochondrial transcripts dominate the top genes          -> Hepatocyte (high-mito)
  7  CD163 68%, MARCO 47%, PTPRC 46%; MYO1F, AOAH                         -> Kupffer/Macrophage
  8  PTPRC 47%, CD247 40%, IKZF1; sub-clustered (Leiden 0.3 on the Harmony graph of cluster 8):
       sub 0, 1: CD247 33-66%, IL7R 18-26%                                -> T/NK
       sub 2:    MZB1 28%, BANK1 14%, PAX5 10%, JCHAIN 10%, CD247 1%      -> B/Plasma
  9  BICC1 98%, PKHD1 95%, ANXA4 90%, KRT7 19%; DCDC2, FGFR2, GLIS3      -> Cholangiocyte
  10 DCN 46%, RELN 29%, PDGFRB 29%, COL1A1 23%; PRKG1, LAMA2, CCBE1      -> Stellate/Fibroblast
  11 PDGFRB 64%, MYH11 33%, ACTA2 28%; CACNA1C, PDE3A, EBF1               -> mesenchymal (smooth-muscle-like).
       MAIN analysis: Stellate/Fibroblast (the discovery atlas has no separate SMC cluster, so mural/SMC nuclei sit
       in its Stellate/Fibroblast lineage). Sensitivity label cell_type_broad_smc_excluded: excluded.
  12 NRXN1, NRXN3, CDH19, XKR4 (Schwann/neural)                           -> Other (excluded; 128 nuclei)
  13 STAB2 44%, PECAM1 38%, RELN 49%; PKHD1L1, SEMA3A, FLRT2              -> Endothelial
Updates processed/gse244832_atlas.h5ad (obs: cell_type, cell_type_broad, cell_type_broad_smc_excluded) and rewrites
results/gse244832_marker_dotplot.png, gse244832_umap.png, gse244832_celltype_counts_per_sample.csv,
gse244832_celltype_pct_by_group.csv, gse244832_cluster_annotation_curated.csv.
Usage: python -I 09c_curate_annotation_gse244832.py <results_dir>
"""
import sys, os
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1]
ATLAS = os.environ.get("GSE244832_ATLAS", "data/GSE244832/processed/gse244832_atlas.h5ad")
KEY, SEED = "leiden_0.5", 0
FINE = {"0": "Endothelial (LSEC)", "1": "Hepatocyte", "2": "Hepatocyte (periportal-like)", "3": "Hepatocyte (pericentral-like)",
        "4": "Cycling", "5": "Hepatocyte (stressed)", "6": "Hepatocyte (high-mito)", "7": "Kupffer/Macrophage",
        "9": "Cholangiocyte", "10": "Stellate/Fibroblast", "11": "Mesenchymal (SMC-like)", "12": "Schwann/neural",
        "13": "Endothelial"}
a = sc.read_h5ad(ATLAS)
fine = a.obs[KEY].astype(str).map(FINE)
m8 = (a.obs[KEY].astype(str) == "8").values
s = a[m8].copy()
sc.pp.neighbors(s, use_rep="X_pca_harmony", n_neighbors=15, random_state=SEED)
sc.tl.leiden(s, resolution=0.3, key_added="sub", random_state=SEED, flavor="igraph", n_iterations=2, directed=False)
sub = s.obs["sub"].astype(str)
G = ["PTPRC", "CD247", "IL7R", "MZB1", "BANK1", "PAX5", "JCHAIN"]
chk = pd.DataFrame(s[:, G].X.toarray() > 0, columns=G).groupby(sub.values).mean().round(2)
print("cluster 8 sub-clusters:\n", chk.to_string())
bcl = chk.index[(chk[["MZB1", "BANK1", "PAX5", "JCHAIN"]].mean(1) > 0.1) & (chk["CD247"] < 0.1)]
assert len(bcl) == 1, chk
fine.loc[s.obs_names] = np.where(sub.values == bcl[0], "B/Plasma", "T/NK")
del s
def broad(f, smc):
    if f.startswith("Hepatocyte"): return "Hepatocyte"
    if f.startswith("Endothelial"): return "Endothelial"
    if f == "Mesenchymal (SMC-like)": return "Stellate/Fibroblast" if smc else "Other"
    if f in ("Cycling", "Schwann/neural"): return f if f == "Cycling" else "Other"
    return f
a.obs["cell_type"] = fine.astype("category")
a.obs["cell_type_broad"] = fine.map(lambda f: broad(f, True)).astype("category")
a.obs["cell_type_broad_smc_excluded"] = fine.map(lambda f: broad(f, False)).astype("category")
assert a.obs["cell_type"].notna().all()
print(pd.crosstab(a.obs["cell_type"], a.obs["cell_type_broad"]).to_string())

TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
ann = pd.read_csv(os.path.join(RES, "gse244832_cluster_annotation.csv"), dtype={"cluster": str})
ann["curated_fine"] = ann.cluster.map(lambda c: FINE.get(c, "T/NK + B/Plasma (sub-clustered)"))
ann["curated_broad"] = ann.cluster.map(lambda c: a.obs.loc[a.obs[KEY].astype(str) == c, "cell_type_broad"].value_counts().to_dict())
ann.to_csv(os.path.join(RES, "gse244832_cluster_annotation_curated.csv"), index=False)

# figures
MARK = {"Hepatocyte": ["ALB", "APOA1", "CYP2E1"], "Cholangiocyte": ["KRT7", "BICC1", "PKHD1"],
        "Endothelial": ["PECAM1", "STAB2", "CLEC4G"], "T/NK": ["PTPRC", "CD247", "IL7R"],
        "Kupffer/Macrophage": ["CD163", "MARCO", "VSIG4"], "Stellate/Fibroblast": ["DCN", "RELN", "PDGFRB", "MYH11"],
        "B/Plasma": ["MZB1", "BANK1", "JCHAIN"], "Cycling": ["MKI67", "TOP2A"]}
order = TYPES + ["Cycling", "Other"]
a.obs["cell_type_broad"] = a.obs["cell_type_broad"].cat.reorder_categories([c for c in order if c in a.obs["cell_type_broad"].cat.categories])
dp = sc.pl.dotplot(a, {k: [g for g in v if g in a.var_names] for k, v in MARK.items()}, groupby="cell_type_broad",
                   use_raw=False, standard_scale="var", show=False, return_fig=True)
dp.savefig(os.path.join(RES, "gse244832_marker_dotplot.png"), dpi=300); plt.close("all")
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, c in zip(axes, ["cell_type_broad", "group", KEY]):
    sc.pl.umap(a, color=c, ax=ax, show=False, legend_fontsize=7, legend_loc="on data" if c == KEY else "right margin", frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(RES, "gse244832_umap.png"), dpi=200); plt.close(fig)

ob = a.obs
cnt = pd.crosstab([ob["sample"], ob["donor"], ob["group"]], ob["cell_type_broad"]); cnt["total"] = cnt.sum(1)
cnt.to_csv(os.path.join(RES, "gse244832_celltype_counts_per_sample.csv"))
ps = pd.crosstab(ob["sample"], ob["cell_type_broad"], normalize="index") * 100
ps = ps.join(ob.groupby("sample", observed=True)["group"].first())
out = pd.concat({"mean_per_sample_pct": ps.groupby("group").mean(),
                 "pooled_pct": pd.crosstab(ob["group"], ob["cell_type_broad"], normalize="index") * 100,
                 "n_nuclei": pd.crosstab(ob["group"], ob["cell_type_broad"])}).round(2)
out.loc[("n_nuclei", "ALL"), :] = ob["cell_type_broad"].value_counts().reindex(out.columns).values
out.to_csv(os.path.join(RES, "gse244832_celltype_pct_by_group.csv"))
print(cnt.to_string()); print(out.to_string())
a.write_h5ad(ATLAS, compression="gzip"); print("saved", ATLAS)
