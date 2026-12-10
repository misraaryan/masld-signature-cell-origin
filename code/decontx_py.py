"""Python implementation of the DecontX model (Yang et al., Genome Biol 2020, 21:57; celda::decontX).
Each nucleus n in cluster k is a mixture: counts ~ (1-theta_n) * phi_k (native profile of k) + theta_n * eta_k, where
eta_k is the contamination profile = native profiles of all OTHER clusters weighted by their total native counts.
theta_n ~ Beta(delta1, delta2). Variational-EM style updates as in the celda reference implementation:
  responsibilities r_ng = (1-theta_n) phi_kg / ((1-theta_n) phi_kg + theta_n eta_kg)
  theta_n = (sum_g x_ng (1-r_ng) + delta2) / (N_n + delta1 + delta2)   [contamination part]
  phi_k  ∝ sum_{n in k} x_ng r_ng + 1e-20 ; eta_k from the other clusters' contamination-free counts.
Run per sample (batch), like celda's `batch` argument. Returns decontaminated counts (x * r) and theta."""
import numpy as np, scipy.sparse as sp

def decontx(X, z, delta=(10.0, 10.0), max_iter=500, tol=1e-3, verbose=False):
    X = sp.csr_matrix(X, dtype=np.float64); n, G = X.shape
    ks, zi = np.unique(z, return_inverse=True); K = len(ks)
    rows = np.repeat(np.arange(n), np.diff(X.indptr)); cols = X.indices; x = X.data
    N = np.asarray(X.sum(1)).ravel()
    theta = np.full(n, 0.1)                       # initial contamination
    # initial native counts = raw counts
    r = np.ones_like(x)
    prev = None
    for it in range(max_iter):
        nat = x * r
        # cluster native profiles phi (K x G)
        M = sp.csr_matrix((nat, (zi[rows], cols)), shape=(K, G)).toarray() + 1e-20
        tot = M.sum(1)
        phi = M / tot[:, None]
        # contamination profile for cluster k: other clusters' native counts, pooled
        allsum = M.sum(0)
        eta = (allsum[None, :] - M); eta = eta / eta.sum(1, keepdims=True)
        kz = zi[rows]
        a = (1 - theta[rows]) * phi[kz, cols]; b = theta[rows] * eta[kz, cols]
        r = a / (a + b)
        cont = np.bincount(rows, weights=x * (1 - r), minlength=n)
        theta = (cont + delta[1] - 1) / (N + delta[0] + delta[1] - 2)
        if prev is not None and np.max(np.abs(theta - prev)) < tol: break
        prev = theta.copy()
    Y = sp.csr_matrix((x * r, cols, X.indptr), shape=(n, G))
    if verbose: print(f"  decontx: {it+1} iterations, median theta {np.median(theta):.3f}")
    return Y, theta


if __name__ == "__main__":
    # Usage: python -I decontx_py.py <data_dir> [n_processes]
    # Runs DecontX per sample (batch) on <data_dir>/qc_labelled.h5ad with cell_type_broad as the clusters, writing
    # <data_dir>/dx_parts/<GSM>.npz (decontaminated counts) and <GSM>_theta.npy (contamination fraction per nucleus).
    import os, sys, anndata as ad, pandas as pd
    from multiprocessing import Pool
    DATA = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    A = ad.read_h5ad(os.path.join(DATA, "qc_labelled.h5ad")); X = A.X.tocsr().astype(np.float32)
    z = A.obs.cell_type_broad.astype(str).values; smp = A.obs["sample"].astype(str).values; del A
    os.makedirs(os.path.join(DATA, "dx_parts"), exist_ok=True)
    def run(s):
        cf = os.path.join(DATA, "dx_parts", f"{s}.npz")
        if os.path.exists(cf): return
        ix = np.where(smp == s)[0]
        y, th = (X[ix], np.zeros(len(ix))) if len(np.unique(z[ix])) < 2 else decontx(X[ix], z[ix])
        sp.save_npz(cf, sp.csr_matrix(y)); np.save(cf.replace(".npz", "_theta.npy"), th)
        print(s, len(ix), "median theta", round(float(np.median(th)), 3), flush=True)
    order = list(pd.Series(smp).value_counts().index)
    if NP == 1 or os.name == "nt": [run(s) for s in order]      # Windows has no fork: run serially
    else:
        with Pool(NP) as pool: list(pool.imap_unordered(run, order))
