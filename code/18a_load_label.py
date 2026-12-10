"""18a - load the 59 GEO count matrices, apply the paper's QC (>=200 genes, <=99th pct UMIs, Scrublet per sample,
genes in >=10 nuclei), and label nuclei with the 7 broad types (Leiden clusters labelled by marker scores built from
the paper's cell-type reference). Output: <out_dir>/qc_labelled.h5ad (raw counts + labels); then run 18a2_relabel.py <out_dir>.
Usage: python -I 18a_load_label.py <gse202379_raw_dir> <results_dir> <out_dir>"""
import sys, os, glob, gzip, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, scanpy as sc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import TYPES, ALLT, load_cache
RAW, RES, OUT = sys.argv[1:4]
meta = pd.read_csv(os.path.join(RES, "sample_metadata.csv")).set_index("GSM")
CACHE = os.path.join(OUT, "raw_concat.h5ad")
mats = []
for fn in ([] if os.path.exists(CACHE) else sorted(glob.glob(os.path.join(RAW, "*-raw_counts.csv.gz")))):
    gsm = os.path.basename(fn).split("_")[0]
    df = pd.read_csv(fn, index_col=0)
    a = ad.AnnData(sp.csr_matrix(df.values.T.astype(np.float32)), obs=pd.DataFrame(index=[f"{gsm}_{c}" for c in df.columns]),
                   var=pd.DataFrame(index=df.index.astype(str)))
    a.obs["sample"] = gsm; a.obs["patient_id"] = meta.loc[gsm, "patient_id"]; mats.append(a); print(gsm, a.shape, flush=True)
if not os.path.exists(CACHE):
    A = ad.concat(mats, join="outer", fill_value=0); A.var_names_make_unique(); del mats; A.write_h5ad(CACHE)
else: A = ad.read_h5ad(CACHE)
sc.pp.calculate_qc_metrics(A, inplace=True, percent_top=None, log1p=False)
p99 = np.percentile(A.obs.total_counts, 99)
A = A[(A.obs.n_genes_by_counts >= 200) & (A.obs.total_counts <= p99)].copy()
sc.pp.filter_genes(A, min_cells=10)
sc.pp.scrublet(A, batch_key="sample", random_state=0)
print("doublets", int(A.obs.predicted_doublet.sum())); A = A[~A.obs.predicted_doublet].copy()
A.layers["counts"] = A.X.copy()
sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
# marker scores from the paper reference (pooled pseudobulk CPM, top 30 genes per type by log-fold over next type)
d = load_cache(RES, "GSE202379"); genes = d["genes"]; ti = [ALLT.index(t) for t in TYPES]
prof = d["C"][:, ti, :].sum(0); prof = prof / prof.sum(1, keepdims=True) * 1e6; lp = np.log2(prof + 1)
ms = {}
for k, t in enumerate(TYPES):
    lfc = lp[k] - np.delete(lp, k, 0).max(0); ok = (prof[k] > 20) & np.isin(genes, A.var_names)
    mk = list(genes[np.where(ok)[0][np.argsort(-lfc[ok])][:30]]); sc.tl.score_genes(A, mk, score_name=f"ms_{k}", random_state=0)
S = A.obs[[f"ms_{k}" for k in range(len(TYPES))]].values
sc.pp.highly_variable_genes(A, n_top_genes=2000, batch_key="sample", flavor="seurat")
B = A[:, A.var.highly_variable].copy(); sc.pp.scale(B, max_value=10); sc.tl.pca(B, n_comps=30, random_state=0)
sc.pp.neighbors(B, n_neighbors=15, random_state=0); sc.tl.leiden(B, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2)
A.obs["leiden"] = B.obs["leiden"].values; del B
Z = (S - S.mean(0)) / S.std(0); cl = A.obs.leiden.values
lab = {c: TYPES[int(np.argmax(Z[cl == c].mean(0)))] for c in np.unique(cl)}
# clusters whose best marker score is weak (mean z < 0.3) are 'Other'
for c in np.unique(cl):
    if Z[cl == c].mean(0).max() < 0.3: lab[c] = "Other"
A.obs["cell_type_broad"] = [lab[c] for c in cl]
print(A.obs.cell_type_broad.value_counts(normalize=True).round(4))
A.X = A.layers.pop("counts"); A.write_h5ad(os.path.join(OUT, "qc_labelled.h5ad"))
