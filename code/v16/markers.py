import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "code")
from revision_common import TYPES, ALLT, SIGS, map_signatures, load_cache
RES = os.environ.get("MASLD_RESULTS", "data/results")
d = load_cache(RES, "GSE202379"); genes = d["genes"]; C = d["C"]
ti = [ALLT.index(t) for t in TYPES]
prof = C[:, ti, :].sum(0); prof = prof / prof.sum(1, keepdims=True) * 1e6
sig_genes, sign = map_signatures(set(genes)); allsig = set(g for s in sig_genes.values() for g in s)
for s, dd in SIGS.items(): allsig |= set(dd["up"]) | set(dd["down"])
lp = np.log2(prof + 1)
rows = []
for N in (25, 50, 100):
    mark = []
    for k, t in enumerate(TYPES):
        lfc = lp[k] - np.delete(lp, k, 0).max(0)
        ok = (prof[k] > 20) & ~np.isin(genes, list(allsig))
        idx = np.where(ok)[0][np.argsort(-lfc[ok])][:N]
        mark += list(genes[idx])
        if N == 50: rows += [dict(cell_type=t, gene=g, rank=i+1) for i, g in enumerate(genes[idx])]
    print(N, "markers listed", len(mark), "unique", len(dict.fromkeys(mark)))
pd.DataFrame(rows).to_csv("results/v16/nnls_markers_50.csv", index=False)
print(pd.DataFrame(rows).groupby("cell_type").size())
