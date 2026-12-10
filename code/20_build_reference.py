"""20 - genome-wide cell-origin reference tables for cell_origin.py.
For every gene: mean log-normalised expression per cell type, top type and specificity (from 07), and the
apportioned bulk share per cell type (share of each patient's pseudobulk counts of the gene by cell type, averaged over patients, as in 11)
for GSE202379 and, where available, GSE244832. Usage: python -I 20_build_reference.py <results_dir> <out_dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import TYPES, ALLT, load_cache
RES, OUT = sys.argv[1:3]
A = pd.read_csv(os.path.join(RES, "signature_localisation", "all_genes_mean_expr_by_celltype.csv.gz"), index_col=0)
out = A.rename(columns={t: f"mean_{t}" for t in TYPES})
for coh, tag in (("GSE202379", "disc"), ("GSE244832", "repl")):
    d = load_cache(RES, coh); C = d["C"].astype(np.float64)               # donors x ALLT x genes
    tot = C.sum(1, keepdims=True)                                          # donor x 1 x gene
    with np.errstate(invalid="ignore", divide="ignore"): f = np.where(tot > 0, C / tot, np.nan)
    share = np.nanmean(f, 0)                                                 # ALLT x genes, donor-averaged (as in 11)
    contrib = (C.sum(1) / C.sum((1, 2))[:, None] * 1e6).mean(0)[None, :]
    S = pd.DataFrame(share.T, index=d["genes"], columns=[f"share_{tag}_{t}" for t in ALLT])
    S[f"share_{tag}_chol_stellate"] = S[f"share_{tag}_Cholangiocyte"] + S[f"share_{tag}_Stellate/Fibroblast"]
    S[f"bulk_cpm_{tag}"] = contrib.sum(0)
    out = out.join(S, how="left")
out.index.name = "gene"
out.round(5).to_csv(os.path.join(OUT, "cell_origin_reference.csv.gz"))
print(out.shape); print(out.loc[["COL1A1", "KRT19", "ALB", "CYP2C19"]].T.round(3).head(30))
