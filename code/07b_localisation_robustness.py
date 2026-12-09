"""
07b_localisation_robustness.py - robustness of the signature localisation result (07) to how cell-type mean
expression is computed. Repeats only: top cell type per gene + 10,000-set expression-decile-matched null.
Signature gene lists are read from 07's mapping (results/signature_localisation/signature_gene_mapping.csv).
Variants:
  MAIN (reference, as in 07): mean over all 97,963 nuclei per broad type.
  A: means from the 38 staged MASLD patients' nuclei only (healthy controls and end-stage explants dropped);
     expression deciles for the null recomputed on the same nuclei.
  B: per-patient-balanced means: mean over patients of the per-patient cell-type mean (all 47 patients;
     a patient is skipped for a type if it has < 20 nuclei of that type), so each patient counts equally.
  C: MAIN means, but genes with specificity (top-type mean / sum over types) < 0.4 are labelled 'unassigned';
     the null applies the same rule to the random genes. Shares use all signature genes as denominator.
Per-nucleus normalisation: normalize_total 1e4 + log1p. 'Cycling' nuclei excluded. Seed 0.
Output: results/signature_localisation_robustness.csv (existing outputs are not touched).
Usage: python -I 07b_localisation_robustness.py <results_dir>
"""
import sys, os, time, threading
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, psutil

RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
CS = {"Cholangiocyte", "Stellate/Fibroblast"}
SIGS = ["Govaere2020", "Moylan2014", "Pantano2021"]
NNULL, SEED, MIN_N, SPEC_MIN = 10000, 0, 20, 0.4
proc = psutil.Process(); PEAK = [0]; T0 = time.time()
def _w():
    while True: PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_w, daemon=True).start()
def log(m): print(f"[{time.time()-T0:5.0f}s] [peak {PEAK[0]/1e9:.2f} GB] {m}", flush=True)

mp = pd.read_csv(os.path.join(RES, "signature_localisation", "signature_gene_mapping.csv"))
sig_genes = {s: list(dict.fromkeys(mp[(mp.signature == s) & mp.found].mapped_to)) for s in SIGS}

obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[["patient_id", "disease_status", "cell_type_broad"]].copy()
q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"))
assert (q.obs_names == obs.index).all()
genes = pd.Index(q.var_names); X = q.X.tocsr(); del q
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
X.data = np.log1p(X.data * np.repeat((1e4 / lib).astype(np.float32), np.diff(X.indptr)))
ct = obs["cell_type_broad"].astype(str).values
pat = obs["patient_id"].astype(str).values
staged = ~obs["disease_status"].isin(["Healthy control", "end stage"]).values

def group_means(keys, mask):
    """Mean expression per key (array of labels) over nuclei in mask; returns DataFrame keys x genes, counts."""
    k = pd.Series(keys)[mask]; codes, uniq = pd.factorize(k)
    idx = np.where(mask)[0]
    G = sp.csr_matrix((np.ones(len(idx), np.float32), (codes, idx)), shape=(len(uniq), X.shape[0]))
    S = np.asarray((G @ X).todense()); n = np.bincount(codes)
    return pd.DataFrame(S / n[:, None], index=uniq, columns=genes), pd.Series(n, index=uniq)

is_type = np.isin(ct, TYPES)
M_main, _ = group_means(ct, is_type)
overall_main = np.asarray(X.mean(0)).ravel()
M_A, nA = group_means(ct, is_type & staged)
# overall mean over staged nuclei without a row copy:
Gs = sp.csr_matrix((np.ones(staged.sum(), np.float32), (np.zeros(staged.sum(), int), np.where(staged)[0])), shape=(1, X.shape[0]))
overall_A = np.asarray((Gs @ X).todense()).ravel() / staged.sum()
PT, nPT = group_means(np.char.add(np.char.add(pat.astype(str), "|"), ct.astype(str)), is_type)
del X
log(f"means computed; staged nuclei {int((is_type & staged).sum())}; patient x type groups {len(PT)}")
keep = nPT[nPT >= MIN_N].index
PTk = PT.loc[keep]; tt = pd.Series([k.split("|")[1] for k in keep], index=keep)
M_B = PTk.groupby(tt.values).mean()
npat_B = tt.value_counts()
log("patients per type (B): " + npat_B.reindex(TYPES).fillna(0).astype(int).to_dict().__repr__())

def run(M, overall, spec_min=None, label=""):
    M = M.reindex(TYPES).fillna(0)[genes]  # a type absent in a variant gets mean 0
    Mv = M.values.T  # genes x types
    top = Mv.argmax(1).astype(int)
    spec = Mv.max(1) / np.where(Mv.sum(1) > 0, Mv.sum(1), np.nan)
    lab = np.array(TYPES, dtype=object)[top]
    if spec_min is not None:
        lab = np.where(np.nan_to_num(spec) >= spec_min, lab, "unassigned")
    is_cs = np.isin(lab, list(CS)); is_hep = lab == "Hepatocyte"
    dec = pd.qcut(pd.Series(overall).rank(method="first"), 10, labels=False).values
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}
    rng = np.random.default_rng(SEED); rows = []
    for s in SIGS:
        gi = np.array([genes.get_loc(g) for g in sig_genes[s]]); ds = dec[gi]
        obs_cs = is_cs[gi].mean(); null = np.empty(NNULL)
        for i in range(NNULL):
            pick = np.concatenate([rng.choice(by_dec[d], (ds == d).sum(), replace=False) for d in range(10) if (ds == d).any()])
            null[i] = is_cs[pick].mean()
        rows.append({"variant": label, "signature": s, "n_genes": len(gi),
                     "n_unassigned": int((lab[gi] == "unassigned").sum()),
                     "hepatocyte_genes": int(is_hep[gi].sum()),
                     "cholangiocyte_genes": int((lab[gi] == "Cholangiocyte").sum()),
                     "stellate_genes": int((lab[gi] == "Stellate/Fibroblast").sum()),
                     "chol_stellate_share": obs_cs, "expected_share": null.mean(),
                     "fold": obs_cs / null.mean() if null.mean() > 0 else np.nan,
                     "null_p": (1 + (null >= obs_cs).sum()) / (1 + NNULL),
                     "genome_unassigned_frac": float((lab == "unassigned").mean())})
    return rows

out = []
out += run(M_main, overall_main, label="MAIN: all nuclei (as 07)")
out += run(M_A, overall_A, label="A: staged MASLD patients only")
out += run(M_B, overall_main, label="B: per-patient balanced")
out += run(M_main, overall_main, spec_min=SPEC_MIN, label="C: specificity >= 0.4")
R = pd.DataFrame(out)
R.round(5).to_csv(os.path.join(RES, "signature_localisation_robustness.csv"), index=False)
pd.set_option("display.width", 250)
print(R.round(4).to_string())
log(f"done; peak RSS {PEAK[0]/1e9:.2f} GB")
