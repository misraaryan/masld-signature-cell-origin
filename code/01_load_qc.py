"""
01_load_qc.py - GSE202379 snRNA-seq (MASLD/MASH liver biopsies)
Steps: parse sample metadata from the GEO series matrix; load each raw-count CSV
(genes x cells) one at a time in gene chunks, convert to sparse float32 cells x genes;
per-sample QC; Scrublet doublet removal (scanpy.pp.scrublet, batch_key=sample).
Outputs (results/): sample_metadata.csv, qc_per_sample_before.csv, qc_nuclei_before_after.csv,
qc_violins_before.png, qc_violins_after.png, qc_filtered.h5ad
Usage: python -I 01_load_qc.py <raw_dir> <results_dir>
"""
import sys, os, re, gc, glob, gzip, time, threading
import numpy as np, pandas as pd, scipy.sparse as sp
import anndata as ad, scanpy as sc, psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 0
np.random.seed(SEED)
RAW, RES = sys.argv[1], sys.argv[2]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
os.makedirs(PROC, exist_ok=True)
os.makedirs(RES, exist_ok=True)
sc.settings.verbosity = 1

# ---- memory watcher ---------------------------------------------------------
proc = psutil.Process(); PEAK = [0]
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.2)
threading.Thread(target=_watch, daemon=True).start()
def mem(tag): print(f"[mem] {tag}: rss={proc.memory_info().rss/1e9:.2f} GB peak={PEAK[0]/1e9:.2f} GB", flush=True)

# ---- 1. sample metadata -----------------------------------------------------
rows = {}
with gzip.open(os.path.join(RAW, "GSE202379_series_matrix.txt.gz"), "rt") as fh:
    for line in fh:
        if not line.startswith("!Sample_"):
            continue
        key, *vals = line.rstrip("\n").split("\t")
        vals = [v.strip('"') for v in vals]
        if key == "!Sample_characteristics_ch1":
            rows.setdefault("chars", []).append(vals)
        elif key in ("!Sample_geo_accession", "!Sample_title"):
            rows[key] = vals
gsm, titles = rows["!Sample_geo_accession"], rows["!Sample_title"]
recs = []
for i, g in enumerate(gsm):
    r = {"GSM": g, "title": titles[i]}
    for row in rows["chars"]:
        v = row[i]
        if ":" in v:
            k, val = v.split(":", 1)
            r[k.strip().lower().replace(" ", "_")] = val.strip()
    recs.append(r)
meta = pd.DataFrame(recs)
meta = meta.rename(columns={"patient_id": "patient_id", "saf_score": "saf_score"})
def f_stage(s):
    m = re.search(r"F(\d)", str(s)) if isinstance(s, str) else None
    return int(m.group(1)) if m else np.nan
meta["F_stage"] = meta.get("saf_score", pd.Series([np.nan]*len(meta))).map(f_stage)
meta["sample_id"] = meta["title"].str.extract(r"-((?:[A-Z]-)?SI[A-Z]{2}\w+)$")[0]  # e.g. B-SITTA3, SITTC3, SIGAA4
meta.to_csv(os.path.join(RES, "sample_metadata.csv"), index=False)
print(meta.drop(columns=["tissue"], errors="ignore").to_string())

# ---- 2. load counts one file at a time --------------------------------------
files = sorted(glob.glob(os.path.join(RAW, "*-raw_counts.csv.gz")))
print(f"{len(files)} raw count files")
adatas, gene_ref = [], None
for f in files:
    base = os.path.basename(f)
    g = base.split("_")[0]
    sid = re.sub(r"^GSM\d+_", "", base).replace("-raw_counts.csv.gz", "")
    blocks, genes = [], []
    for chunk in pd.read_csv(f, index_col=0, chunksize=4000):
        genes.extend(chunk.index.astype(str))
        blocks.append(sp.csr_matrix(chunk.to_numpy(dtype=np.float32).T))
        cells = chunk.columns
        del chunk
    X = sp.hstack(blocks, format="csr"); del blocks
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=[f"{sid}_{c}" for c in cells]),
                   var=pd.DataFrame(index=pd.Index(genes, name="gene")))
    a.var_names_make_unique()
    a.obs["GSM"], a.obs["sample"] = g, sid
    if gene_ref is None:
        gene_ref = list(a.var_names)
    elif list(a.var_names) != gene_ref:
        print(f"  NOTE: gene list differs in {sid} ({a.n_vars} genes)")
    adatas.append(a); gc.collect()
mem("after loading all files")
adata = ad.concat(adatas, join="inner")  # all 59 files share an identical gene list
del adatas; gc.collect()
adata.X = adata.X.astype(np.float32).tocsr()

md = meta.set_index("GSM")
for col in ["patient_id", "disease_status", "saf_score", "F_stage", "gender", "age", "liver_lobe"]:
    if col in md.columns:
        adata.obs[col] = adata.obs["GSM"].map(md[col]).values
adata.obs["F_stage"] = pd.to_numeric(adata.obs["F_stage"], errors="coerce")
print(adata)
mem("after concat")

# ---- 3. QC metrics ------------------------------------------------------------
adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
print("mito genes found:", int(adata.var["mt"].sum()))
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
qcb = adata.obs.groupby("sample", observed=True).agg(
    n_nuclei=("n_genes_by_counts", "size"),
    median_genes=("n_genes_by_counts", "median"),
    median_counts=("total_counts", "median"),
    median_pct_mt=("pct_counts_mt", "median"),
    p99_counts=("total_counts", lambda x: np.percentile(x, 99)))
qcb.to_csv(os.path.join(RES, "qc_per_sample_before.csv"))

def violins(a, fn, title):
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    order = sorted(a.obs["sample"].unique())
    for ax, k in zip(axes, ["n_genes_by_counts", "total_counts", "pct_counts_mt"]):
        data = [a.obs.loc[a.obs["sample"] == s, k].values for s in order]
        ax.violinplot(data, showmedians=True, showextrema=False)
        ax.set_ylabel(k); ax.set_yscale("log" if k != "pct_counts_mt" else "linear")
    axes[-1].set_xticks(range(1, len(order) + 1)); axes[-1].set_xticklabels(order, rotation=90, fontsize=7)
    axes[0].set_title(title); fig.tight_layout(); fig.savefig(fn, dpi=150); plt.close(fig)
violins(adata, os.path.join(RES, "qc_violins_before.png"), "QC before filtering (per sample)")

n_before = adata.obs["sample"].value_counts()
p99 = adata.obs.groupby("sample", observed=True)["total_counts"].transform(lambda x: np.percentile(x, 99))
keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["total_counts"] <= p99) & (adata.obs["pct_counts_mt"] < 5)
n_low_genes = (adata.obs["n_genes_by_counts"] < 200).groupby(adata.obs["sample"], observed=True).sum()
n_high_counts = (adata.obs["total_counts"] > p99).groupby(adata.obs["sample"], observed=True).sum()
n_high_mt = (adata.obs["pct_counts_mt"] >= 5).groupby(adata.obs["sample"], observed=True).sum()
adata = adata[keep.values].copy()
sc.pp.filter_genes(adata, min_cells=10)
n_after_qc = adata.obs["sample"].value_counts()
print(f"after nucleus/gene QC: {adata.n_obs} nuclei x {adata.n_vars} genes"); mem("after QC")

# ---- 4. Scrublet per sample -------------------------------------------------------
sc.pp.scrublet(adata, batch_key="sample", random_state=SEED)
n_dbl = adata.obs["predicted_doublet"].astype(bool).groupby(adata.obs["sample"], observed=True).sum()
print("predicted doublets:", int(n_dbl.sum()))
adata = adata[~adata.obs["predicted_doublet"].astype(bool).values].copy()
n_final = adata.obs["sample"].value_counts()
mem("after scrublet")

tab = pd.DataFrame({"n_before": n_before, "low_genes_lt200": n_low_genes, "counts_gt_p99": n_high_counts,
                    "mito_ge5pct": n_high_mt, "after_qc": n_after_qc, "doublets_removed": n_dbl,
                    "n_after": n_final}).fillna(0).astype(int)
tab.index.name = "sample"
tab = tab.join(meta.set_index("sample_id")[["GSM", "patient_id", "disease_status", "saf_score", "F_stage"]])
tab.loc["TOTAL", tab.columns[:7]] = tab.iloc[:, :7].sum()
tab.to_csv(os.path.join(RES, "qc_nuclei_before_after.csv"))
print(tab.to_string())
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
violins(adata, os.path.join(RES, "qc_violins_after.png"), "QC after filtering + doublet removal (per sample)")

adata.write_h5ad(os.path.join(PROC, "qc_filtered.h5ad"), compression="gzip")
mem("done"); print(f"FINAL: {adata.n_obs} nuclei x {adata.n_vars} genes")
