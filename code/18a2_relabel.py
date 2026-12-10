"""18a2 - cluster labels by raw marker scores: a cluster takes the type with the highest mean score if that score is
>= 0.1 and exceeds the second-highest by >= 0.1; otherwise 'Other' (ambiguous / low-quality clusters)."""
import sys, os, anndata as ad, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import TYPES
fn = os.path.join(sys.argv[1], "qc_labelled.h5ad"); A = ad.read_h5ad(fn)
S = A.obs[[f"ms_{k}" for k in range(7)]]; S.columns = TYPES; g = S.groupby(A.obs.leiden, observed=True).mean()
lab = {}
for c, r in g.iterrows():
    top2 = r.nlargest(2); lab[c] = top2.index[0] if (top2.iloc[0] >= 0.1 and top2.iloc[0] - top2.iloc[1] >= 0.1) else "Other"
A.obs["cell_type_broad"] = A.obs.leiden.map(lab).astype(str)
print(A.obs.cell_type_broad.value_counts(normalize=True).round(4)); print(A.n_obs)
A.write_h5ad(fn)
