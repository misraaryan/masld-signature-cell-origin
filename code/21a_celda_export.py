import os; os.makedirs("celda_check", exist_ok=True)
"""Export six libraries (counts + labels) for the R celda decontX check (run 21b_celda_decontx.R next)."""
import numpy as np, pandas as pd, anndata as ad, scipy.io as sio, scipy.sparse as sp, os
A = ad.read_h5ad(os.environ.get('QC_H5AD', 'data/qc_labelled.h5ad'), backed='r')
smp = A.obs['sample'].astype(str).values; z = A.obs.cell_type_broad.astype(str).values
vc = pd.Series(smp).value_counts()
# 6 libraries spanning sizes: 2 large, 2 median, 2 small
pick = list(vc.index[[0, 1, len(vc)//2, len(vc)//2+1, len(vc)-3, len(vc)-2]])
for s in pick:
    ix = np.where(smp == s)[0]
    X = sp.csr_matrix(A.X[ix[0]:ix[-1]+1][ix-ix[0]]) if np.all(np.diff(ix)==1) else sp.csr_matrix(A[ix].X)
    keep = np.asarray(X.sum(0)).ravel() > 0
    sio.mmwrite(f'celda_check/{s}.mtx', X[:, keep].T.tocoo())   # genes x cells for celda
    np.save(f'celda_check/{s}_keep.npy', keep)
    pd.Series(z[ix]).to_csv(f'celda_check/{s}_z.csv', index=False, header=False)
    print(s, len(ix), keep.sum(), pd.Series(z[ix]).value_counts().to_dict())
