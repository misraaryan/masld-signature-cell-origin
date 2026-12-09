"""
09_replication_gse244832.py - independent replication cohort: GSE244832 (Kim et al., J Hepatol 2025;82:882-897,
doi 10.1016/j.jhep.2024.10.044), snRNA-seq of 18 human livers (5 NORMAL, 4 MASL, 9 MASH; 10x, Cell Ranger 3.0.2).

Input (GEO supplementary, unpacked to <raw>/ext/processed_files): hLIVER_counts.mtx (MatrixMarket text, genes x
cells, raw UMI counts, already filtered by the authors in Seurat), hLIVER_genes.csv, hLIVER_cells.csv,
hLIVER_metadata.csv (orig.ident, nCount/nFeature/percent.mt, condition, seurat_clusters); plus
GSE244832_240605_18liver_metadata.xlsx (donor -> condition). Group labels are taken from the xlsx, which agrees
with the GEO sample records; the 2023 metadata.csv has JB321 and JB337 swapped (NASH/NAFL) - logged.
No fibrosis stage is provided per donor.

Stage A (QC, same idea as 01):
- per sample: >=200 genes, total counts <= that sample's 99th percentile (computed on all of the sample's cells,
  from the authors' nCount_RNA), mitochondrial (MT-) fraction < 5%;
- memory: the 3.2 GB text matrix is streamed in chunks and only a random subset (seed 0) of up to 3,300
  QC-passing cells per sample is kept (10% head-room for doublet removal);
- scanpy scrublet per sample (batch_key=sample, seed 0), doublets removed, then capped at 3,000 nuclei per sample
  (random, seed 0); genes detected in >=10 nuclei kept. Saved: processed/gse244832_qc_filtered.h5ad (raw counts).
Stage B (as 02/03): HVG seurat_v3 (2,000, batch_key=sample) on counts, normalize_total 1e4 + log1p, scale, PCA 50,
Harmony (sample), neighbours 15, UMAP, Leiden 0.5 (igraph). Each cluster gets the 02 marker-score label (best of the
marker sets); a 'Cycling' call requires MKI67 in >=10% of the cluster's nuclei, otherwise the second-best set is
used (the 02 failure mode fixed by hand in 03). 'Smooth muscle' and 'Cycling' are kept as labels but are not among
the 7 broad types used downstream. The authors' seurat_clusters are cross-tabulated against our clusters as a check.
Outputs: processed/gse244832_atlas.h5ad; results/gse244832_marker_dotplot.png, gse244832_umap.png,
gse244832_cluster_annotation.csv, gse244832_cluster_vs_author_clusters.csv, gse244832_qc_per_sample.csv,
gse244832_celltype_counts_per_sample.csv, gse244832_celltype_pct_by_group.csv
Usage: python -I 09_replication_gse244832.py <raw_dir> <results_dir>
"""
import sys, os, re, gc, time, threading, zipfile, warnings
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, scanpy as sc, harmonypy, psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED, CAP, PRESEL = 0, 3000, 3300
RAW, RES = sys.argv[1], sys.argv[2]
EXT = os.path.join(RAW, "ext", "processed_files")
PROC = os.environ.get("GSE244832_PROC", "data/GSE244832/processed"); os.makedirs(PROC, exist_ok=True)
QCF, ATLAS = os.path.join(PROC, "gse244832_qc_filtered.h5ad"), os.path.join(PROC, "gse244832_atlas.h5ad")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
proc = psutil.Process(); PEAK = [0]; T0 = time.time()
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_watch, daemon=True).start()
def log(m): print(f"[{time.time()-T0:6.0f}s] [mem {proc.memory_info().rss/1e9:.2f}/peak {PEAK[0]/1e9:.2f} GB] {m}", flush=True)

def read_xlsx_rows(fn):
    """Minimal xlsx reader (no openpyxl): list of rows of cell strings from every sheet."""
    z = zipfile.ZipFile(fn)
    ss = [re.sub("<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode())] \
        if "xl/sharedStrings.xml" in z.namelist() else []
    rows = []
    for n in sorted(x for x in z.namelist() if x.startswith("xl/worksheets/sheet")):
        for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read(n).decode()):
            out = []
            for attrs, body in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row):
                v = re.search(r"<v>(.*?)</v>", body or ""); t = re.search(r't="(\w+)"', attrs)
                val = v.group(1) if v else ""
                if t and t.group(1) == "s" and v: val = ss[int(val)]
                out.append(val)
            rows.append(out)
    return rows

# ---------------------------------------------------------------------------------------------------------------
if not os.path.exists(QCF):
    meta = pd.read_csv(os.path.join(EXT, "hLIVER_metadata.csv"), index_col=0)
    cells = pd.read_csv(os.path.join(EXT, "hLIVER_cells.csv"), header=None)[0].values
    genes = pd.read_csv(os.path.join(EXT, "hLIVER_genes.csv"), header=None)[0].astype(str).values
    assert (meta.index.values == cells).all()
    meta["sample"] = meta["orig.ident"].str.replace("JB", "JB_", regex=False)
    xl = [r for r in read_xlsx_rows(os.path.join(RAW, "GSE244832_240605_18liver_metadata.xlsx")) if len(r) >= 5 and r[1].startswith("JB_")]
    don = pd.DataFrame([r[1:5] for r in xl], columns=["sample", "donor", "group", "GSM"]).set_index("sample")
    log("donor table:\n" + don.to_string())
    meta["group"] = meta["sample"].map(don["group"]); meta["donor"] = meta["sample"].map(don["donor"]); meta["GSM"] = meta["sample"].map(don["GSM"])
    auth = meta.groupby("sample")["condition"].first().map({"NAFL": "MASL", "NASH": "MASH", "NORMAL": "NORMAL"})
    diff = auth[auth != don["group"].reindex(auth.index)]
    log(f"author metadata.csv condition differs from xlsx/GEO for: {diff.to_dict()} (xlsx used)")
    assert meta["group"].notna().all()
    # QC on all cells (authors' metrics computed on this same matrix; verified below on kept cells)
    p99 = meta.groupby("sample")["nCount_RNA"].transform(lambda x: np.percentile(x, 99))
    qc = (meta["nFeature_RNA"] >= 200) & (meta["nCount_RNA"] <= p99) & (meta["percent.mt"] < 5)
    rng = np.random.default_rng(SEED); keep_idx = []
    for s, d in meta[qc].groupby("sample"):
        ix = meta.index.get_indexer(d.index)
        keep_idx.append(np.sort(rng.choice(ix, PRESEL, replace=False)) if len(ix) > PRESEL else ix)
    keep_idx = np.sort(np.concatenate(keep_idx))
    tab = pd.DataFrame({"n_author_filtered": meta.groupby("sample").size(),
                        "low_genes_lt200": (meta.nFeature_RNA < 200).groupby(meta["sample"]).sum(),
                        "counts_gt_p99": (meta.nCount_RNA > p99).groupby(meta["sample"]).sum(),
                        "mito_ge5pct": (meta["percent.mt"] >= 5).groupby(meta["sample"]).sum(),
                        "after_qc": qc.groupby(meta["sample"]).sum()})
    tab["preselected"] = pd.Series(meta["sample"].values[keep_idx]).value_counts()
    log(f"QC pass {int(qc.sum())}/{len(meta)}; preselected {len(keep_idx)} cells; streaming matrix")
    # stream the MatrixMarket text file (1-based gene, cell, value)
    pos = np.full(len(cells), -1, np.int64); pos[keep_idx] = np.arange(len(keep_idx))
    fn = os.path.join(EXT, "hLIVER_counts.mtx.gz")
    with open(fn, "rb") as fh: gz = fh.read(2) == b"\x1f\x8b"
    blocks = []; nread = 0
    reader = pd.read_csv(fn, sep=" ", comment="%", header=None, skiprows=1, names=["g", "c", "v"],
                         dtype={"g": np.int32, "c": np.int32, "v": np.float32}, chunksize=10_000_000,
                         compression="gzip" if gz else None, engine="c")
    first = True
    for ch in reader:
        if first:  # first data line is the dimension line "27200 128223 nnz"
            hdr = ch.iloc[0]; assert int(hdr.g) == len(genes) and int(hdr.c) == len(cells); ch = ch.iloc[1:]; first = False
        nread += len(ch)
        r = pos[ch["c"].values - 1]; m = r >= 0
        blocks.append(sp.csr_matrix((ch["v"].values[m], (r[m], ch["g"].values[m] - 1)), shape=(len(keep_idx), len(genes)), dtype=np.float32))
        del ch, r, m
        if len(blocks) >= 4: blocks = [sum(blocks[1:], blocks[0]).tocsr()]
        log(f"  read {nread/1e6:.0f}M entries")
    X = sum(blocks[1:], blocks[0]).tocsr() if len(blocks) > 1 else blocks[0]; del blocks; gc.collect()
    obs = meta.iloc[keep_idx][["sample", "donor", "GSM", "group", "nCount_RNA", "nFeature_RNA", "percent.mt", "seurat_clusters"]].copy()
    obs = obs.rename(columns={"seurat_clusters": "author_cluster"}); obs["author_cluster"] = obs["author_cluster"].astype(str)
    a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene"))); a.var_names_make_unique()
    tot = np.asarray(a.X.sum(1)).ravel()
    log(f"matrix loaded {a.shape}; total-count agreement with author nCount_RNA: {np.mean(np.isclose(tot, a.obs.nCount_RNA)):.4f}")
    a.var["mt"] = a.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    sc.pp.scrublet(a, batch_key="sample", random_state=SEED)
    dbl = a.obs["predicted_doublet"].astype(bool)
    tab["doublets_removed"] = dbl.groupby(a.obs["sample"]).sum()
    a = a[~dbl.values].copy()
    rng = np.random.default_rng(SEED); sel = []
    for s, d in a.obs.groupby("sample", observed=True):
        ix = a.obs_names.get_indexer(d.index)
        sel.append(np.sort(rng.choice(ix, CAP, replace=False)) if len(ix) > CAP else ix)
    a = a[np.sort(np.concatenate(sel))].copy()
    sc.pp.filter_genes(a, min_cells=10)
    tab["n_final"] = a.obs["sample"].value_counts()
    tab = tab.join(don[["donor", "group", "GSM"]]); tab.loc["TOTAL"] = tab.sum(numeric_only=True)
    tab.to_csv(os.path.join(RES, "gse244832_qc_per_sample.csv"))
    log("QC table:\n" + tab.to_string())
    a.write_h5ad(QCF, compression="gzip"); log(f"saved {QCF}: {a.shape}"); del a, X; gc.collect()

# ---------------------------------------------------------------------------------------------------------------
a = sc.read_h5ad(QCF); log(f"loaded {a.shape}")
for span in (0.3, 0.5, 0.8, 1.0):
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat_v3", batch_key="sample", span=span); log(f"HVG span {span}"); break
    except ValueError as e:
        log(f"HVG span={span} failed: {e}")
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
hv = a[:, a.var["highly_variable"]].copy(); sc.pp.scale(hv, max_value=10)
sc.tl.pca(hv, n_comps=50, random_state=SEED, svd_solver="arpack")
a.obsm["X_pca"] = hv.obsm["X_pca"]; a.uns["pca"] = hv.uns["pca"]; del hv
ho = harmonypy.run_harmony(a.obsm["X_pca"], a.obs, "sample", random_state=SEED, max_iter_harmony=20)
Z = np.asarray(ho.Z_corr); Z = Z.T if Z.shape[0] != a.n_obs else Z
a.obsm["X_pca_harmony"] = Z.astype(np.float32)
sc.pp.neighbors(a, use_rep="X_pca_harmony", n_neighbors=15, random_state=SEED)
sc.tl.umap(a, random_state=SEED)
KEY = "leiden_0.5"
sc.tl.leiden(a, resolution=0.5, key_added=KEY, random_state=SEED, flavor="igraph", n_iterations=2, directed=False)
log(f"leiden 0.5: {a.obs[KEY].nunique()} clusters")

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
present = {k: [g for g in v if g in a.var_names] for k, v in MARKERS.items()}
log(f"missing markers: { {k: sorted(set(v) - set(present[k])) for k, v in MARKERS.items() if set(v) - set(present[k])} }")
col = {ct: "score_" + ct.replace("/", "_").replace(" ", "_") for ct in present}
for ct, gl in present.items():
    sc.tl.score_genes(a, gl, score_name=col[ct], use_raw=False, random_state=SEED)
sc.tl.rank_genes_groups(a, KEY, method="wilcoxon", use_raw=False, n_genes=30)
top = pd.DataFrame({c: [a.uns["rank_genes_groups"]["names"][i][c] for i in range(15)] for c in a.obs[KEY].cat.categories})
cs = a.obs.groupby(KEY, observed=True)[list(col.values())].mean()
mki = pd.Series(np.asarray((a[:, "MKI67"].X > 0).todense()).ravel(), index=a.obs_names).groupby(a.obs[KEY], observed=True).mean() \
    if "MKI67" in a.var_names else pd.Series(0.0, index=cs.index)
rows, broad = [], {}
for cl in cs.index:
    srt = cs.loc[cl].sort_values(ascending=False); inv = {v: k for k, v in col.items()}
    best, second = inv[srt.index[0]], inv[srt.index[1]]
    label = best
    if best == "Cycling" and mki[cl] < 0.10: label = second
    ambiguous = (srt.iloc[0] <= 0.1) or (srt.iloc[0] - srt.iloc[1] < 0.25 * abs(srt.iloc[0]))
    broad[cl] = label
    sub = a.obs[KEY] == cl
    pct = {g: float((a[sub.values, g].X > 0).mean()) for g in present[label]}
    ac = a.obs.loc[sub, "author_cluster"].value_counts(normalize=True)
    rows.append({"cluster": cl, "n_nuclei": int(sub.sum()), "broad_label": label, "ambiguous": ambiguous,
                 "best_set": best, "best_score": round(srt.iloc[0], 3), "second_set": second, "second_score": round(srt.iloc[1], 3),
                 "MKI67_pct": round(mki[cl], 3), "marker_pct_expr": "; ".join(f"{g}:{p:.0%}" for g, p in pct.items()),
                 "top_sample_pct": round(a.obs.loc[sub, "sample"].value_counts(normalize=True).iloc[0] * 100, 1),
                 "main_author_cluster": f"{ac.index[0]} ({ac.iloc[0]:.0%})", "top_DE_genes": ", ".join(top[cl].head(10))})
ANN = pd.DataFrame(rows); ANN.to_csv(os.path.join(RES, "gse244832_cluster_annotation.csv"), index=False)
log("cluster annotation:\n" + ANN.drop(columns=["top_DE_genes"]).to_string())
a.obs["cell_type_broad"] = a.obs[KEY].map(broad).astype("category")
xt = pd.crosstab(a.obs[KEY], a.obs["author_cluster"].astype(int)); xt.to_csv(os.path.join(RES, "gse244832_cluster_vs_author_clusters.csv"))
ab = pd.crosstab(a.obs["author_cluster"].astype(int), a.obs["cell_type_broad"], normalize="index").round(3)
log("author cluster -> our broad type (row fractions):\n" + ab.to_string())

# figures
sc.settings.figdir = RES
dp = sc.pl.dotplot(a, {k: v for k, v in present.items()}, groupby="cell_type_broad", use_raw=False,
                   standard_scale="var", show=False, return_fig=True)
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
pooled = pd.crosstab(ob["group"], ob["cell_type_broad"], normalize="index") * 100
out = pd.concat({"mean_per_sample_pct": ps.groupby("group").mean(), "pooled_pct": pooled,
                 "n_nuclei": pd.crosstab(ob["group"], ob["cell_type_broad"])}).round(2)
out.to_csv(os.path.join(RES, "gse244832_celltype_pct_by_group.csv"))
log("counts per sample:\n" + cnt.to_string()); log("by group:\n" + out.to_string())
del a.uns["rank_genes_groups"]
a.write_h5ad(ATLAS, compression="gzip"); log(f"saved {ATLAS}; peak {PEAK[0]/1e9:.2f} GB")
