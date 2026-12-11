import glob, gzip, os, pandas as pd, numpy as np
m = pd.read_csv("results/v16/nnls_markers_50.csv")
fn = sorted(glob.glob(os.path.join(os.environ.get("GSE135251_DIR", "data/GSE135251"), "*.counts.txt.gz")))[0]
ens = pd.read_csv(fn, sep="\t", header=None, index_col=0).index
ens = [e.split(".")[0] for e in ens if not e.startswith("__")]
import sys; sys.path.insert(0, "code")
from revision_common import load_cache
genes = set(load_cache(os.environ.get("MASLD_RESULTS", "data/results"), "GSE202379")["genes"])
H = pd.read_csv("data/annotation/hgnc_complete_set.txt", sep="\t", usecols=["symbol","alias_symbol","prev_symbol","ensembl_gene_id"], dtype=str).dropna(subset=["ensembl_gene_id"])
def to_sym(r):
    if r.symbol in genes: return r.symbol
    for c in ("prev_symbol","alias_symbol"):
        if isinstance(r[c], str):
            for a in r[c].split("|"):
                if a in genes: return a
    return r.symbol
H["s"] = H.apply(to_sym, axis=1); e2s = dict(zip(H.ensembl_gene_id, H.s))
bulk = set(e2s[e] for e in ens if e in e2s)
m["in_bulk"] = m.gene.isin(bulk)
print("in bulk:", m.in_bulk.sum(), "of", len(m)); print(m.groupby("cell_type").in_bulk.sum())
m.to_csv("results/v16/nnls_markers_50.csv", index=False)
