"""18c - low-memory summaries from raw and DecontX counts, one sample at a time:
per cell type: sum of log-normalised expression and nuclei count (-> means), raw-count sums;
per patient: hepatocyte pseudobulk and whole-biopsy pseudobulk counts; overall mean log-normalised expression.
Needs <data_dir>/qc_labelled.h5ad (18a/18a2) and <data_dir>/dx_parts/<GSM>.npz from run_decontx (decontx_py.py).
Output: <data_dir>/summaries.npz
Usage: python -I 18c_stream_summaries.py <data_dir>"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from revision_common import TYPES
DATA = sys.argv[1]
A = ad.read_h5ad(os.path.join(DATA, "qc_labelled.h5ad"), backed="r")
obs = A.obs; genes = np.array(A.var_names); G = len(genes)
z = obs.cell_type_broad.astype(str).values; smp = obs["sample"].astype(str).values; pid = obs.patient_id.astype(str).values
TT = TYPES + ["Other"]; pats = sorted(set(pid))
out = {}
for lab in ("raw", "decontX"):
    out[lab] = dict(lsum=np.zeros((len(TT), G)), csum=np.zeros((len(TT), G)), n=np.zeros(len(TT)),
                    hep=np.zeros((len(pats), G)), whole=np.zeros((len(pats), G)), ltot=np.zeros(G))
theta = np.zeros(len(z))
for s in np.unique(smp):
    ix = np.where(smp == s)[0]
    Xr = sp.csr_matrix(A.X[ix[0]:ix[-1] + 1]) if (np.diff(ix) == 1).all() else sp.csr_matrix(A[ix].X)
    cf = os.path.join(DATA, "dx_parts", f"{s}.npz"); Xd = sp.load_npz(cf).tocsr(); theta[ix] = np.load(cf.replace(".npz", "_theta.npy"))
    zs, p = z[ix], pats.index(pid[ix[0]])
    for lab, M in (("raw", Xr), ("decontX", Xd)):
        M = M.astype(np.float64); lib = np.asarray(M.sum(1)).ravel(); lib[lib == 0] = 1
        L = sp.diags(1e4 / lib) @ M; L.data = np.log1p(L.data); o = out[lab]
        o["ltot"] += np.asarray(L.sum(0)).ravel()
        for k, t in enumerate(TT):
            m = zs == t
            if m.any():
                o["lsum"][k] += np.asarray(L[m].sum(0)).ravel(); o["csum"][k] += np.asarray(M[m].sum(0)).ravel(); o["n"][k] += m.sum()
        o["hep"][p] += np.asarray(M[zs == "Hepatocyte"].sum(0)).ravel(); o["whole"][p] += np.asarray(M.sum(0)).ravel()
    print(s, flush=True)
np.savez_compressed(os.path.join(DATA, "summaries.npz"), genes=genes, pats=np.array(pats), types=np.array(TT), theta=theta,
                    z=z, pid=pid, **{f"{lab}_{k}": v for lab, o in out.items() for k, v in o.items()})
print("done")
