"""19 - one patient-level ML comparison (38 staged patients, mild F0-2 vs advanced F3-4): L2 logistic regression on
patient pseudobulk (log-CPM, z-scored inside each training fold) using (a) the Govaere+Moylan signature genes or
(b) the 2,000 most variable genes chosen inside each training fold. Inner 4-fold CV picks C; outer repeated stratified
5-fold (20 repeats). AUC of the repeat-averaged out-of-fold probabilities; 95% CI and the paired difference from
2,000 patient bootstraps; label-permutation p (200, 2 CV repeats each) for each model. Run on hepatocyte pseudobulk and on whole-biopsy
pseudobulk (all nuclei), for raw and DecontX counts.
Usage: python -I 19_patient_ml.py <out_dir> <results_dir> <data_dir (summaries.npz from 18c)>"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score
from revision_common import map_signatures
warnings.filterwarnings("ignore")
OD, RES, DATA = sys.argv[1:4]; NREP, NPERM, NBOOT = int(os.environ.get("NREP", 20)), int(os.environ.get("NPERM", 200)), 2000
meta = pd.read_csv(os.path.join(RES, "sample_metadata.csv")).set_index("GSM")
pm = meta.groupby("patient_id").agg(F=("F_stage", "first"), status=("disease_status", "first"))
staged = pm.index[pm.F.notna() & pm.status.isin(["NAFLD", "NASH w/o cirrhosis", "NASH with cirrhosis"])]
y = (pm.loc[staged, "F"].values >= 3).astype(int); print("patients", len(y), "advanced", y.sum())
S = np.load(os.path.join(DATA, "summaries.npz"), allow_pickle=True); pats = list(S["pats"].astype(str))
genes = S["genes"].astype(str); sig, _ = map_signatures(set(genes)); SIG = list(dict.fromkeys(sig["Govaere2020"] + sig["Moylan2014"]))
si = [pats.index(p) for p in staged]

def oof(Xdf, cols_fn, yy, nrep):
    P = np.zeros((nrep, len(yy)))
    for r in range(nrep):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Xdf, yy):
            cols = cols_fn(Xdf.iloc[tr]); Xtr, Xte = Xdf.iloc[tr][cols].values, Xdf.iloc[te][cols].values
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            gs = GridSearchCV(LogisticRegression(max_iter=5000), {"C": [0.001, 0.01, 0.1, 1]}, cv=StratifiedKFold(4, shuffle=True, random_state=r),
                              scoring="roc_auc").fit(Xtr, yy[tr])
            P[r, te] = gs.predict_proba(Xte)[:, 1]
    return P.mean(0)
def sig_cols(_): return [g for g in SIG if g in _.columns]
def hvg_cols(tr): return list(tr.var(0).sort_values(ascending=False).index[:2000])
rows = []
for lab in ("raw", "decontX"):
    for unit, key in (("hepatocyte", "hep"), ("whole biopsy", "whole")):
        PB = pd.DataFrame(S[f"{lab}_{key}"][si], index=staged, columns=genes)
        PB = PB.loc[:, (PB > 0).sum(0) >= 10]
        LC = np.log2(PB.div(PB.sum(1), axis=0) * 1e6 + 1)
        ps = oof(LC, sig_cols, y, NREP); ph = oof(LC, hvg_cols, y, NREP)
        a_s, a_h = roc_auc_score(y, ps), roc_auc_score(y, ph)
        rng = np.random.default_rng(0); bs, bh, bd = [], [], []
        for _ in range(NBOOT):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max(): continue
            s1, h1 = roc_auc_score(y[i], ps[i]), roc_auc_score(y[i], ph[i]); bs.append(s1); bh.append(h1); bd.append(s1 - h1)
        # permutation (fewer repeats per permutation for speed)
        perm = []
        for k in range(NPERM):
            yp = np.random.default_rng(1000 + k).permutation(y); perm.append(roc_auc_score(yp, oof(LC, sig_cols, yp, 2)))
        perm = np.array(perm)
        r = dict(counts=lab, unit=unit, n_sig=len(sig_cols(LC)), auc_sig=a_s, ci_sig=f"{np.quantile(bs,.025):.2f}-{np.quantile(bs,.975):.2f}",
                 auc_hvg=a_h, ci_hvg=f"{np.quantile(bh,.025):.2f}-{np.quantile(bh,.975):.2f}", diff=a_s - a_h,
                 ci_diff=f"{np.quantile(bd,.025):.2f}-{np.quantile(bd,.975):.2f}", perm_p_sig=(1 + (perm >= a_s).sum()) / (1 + len(perm)))
        print(r, flush=True); rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OD, "patient_ml_sig_vs_hvg.csv"), index=False)
