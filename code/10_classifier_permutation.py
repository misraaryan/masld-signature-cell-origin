"""
10_classifier_permutation.py - patient-label permutation test for the two best classifiers of 05
(Hepatocyte / RandomForest, T/NK / LinearSVC; GSE202379 staged patients, mild F0-2 vs advanced F3-4).

Same data and pipeline as 05_classifiers.py:
- the same nuclei (selection loop replicated over all 7 types so the seed-0 RNG stream is identical:
  cap 300 nuclei per patient, patients with <20 nuclei dropped), per-nucleus normalize_total(1e4) + log1p;
- StratifiedGroupKFold(5, groups=patient, shuffle, seed s) for s in the repeat seeds; inside each training
  fold top 2,000 HVGs (seurat) + StandardScaler fit on train, clip +-10; same model hyper-parameters.
Permutation: the patient-level mild/advanced labels are shuffled across patients (all nuclei of a patient
keep a common label), seed 0. The CV partitions and in-fold HVG/scaling are computed once from the
observed labels and reused (HVG/scaling do not use labels; the partition is held fixed so that only the
label-to-patient assignment changes); only the classifier is refit. Patient score = mean nucleus
probability, averaged over repeats; statistic = patient-level AUC.
p = (1 + #{null AUC >= observed}) / (1 + n_perm). The observed AUC is recomputed with exactly the same
number of repeats as the permutations.
Usage:
  python -I 10_classifier_permutation.py <results_dir> time <celltype> <model> <n_rep>
  python -I 10_classifier_permutation.py <results_dir> run  <celltype> <model> <n_rep> <n_perm>
  python -I 10_classifier_permutation.py <results_dir> combine
"""
import sys, os, time, json, threading, warnings
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, psutil
import scipy.sparse as sp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
RES, MODE = sys.argv[1], sys.argv[2]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
OUT = os.path.join(RES, "classifiers")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
CAP, MIN_N, N_HVG, NJ, PERM_SEED = 300, 20, 2000, 6, 0

proc = psutil.Process(); PEAK = [0]; T0 = time.time()
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_watch, daemon=True).start()
def log(m): print(f"[{time.time()-T0:6.0f}s] [mem {proc.memory_info().rss/1e9:.2f}/peak {PEAK[0]/1e9:.2f} GB] {m}", flush=True)
def slug(t): return t.replace("/", "_")

def build_one(target):
    """Replicates 05.build_datasets() selection exactly, but only extracts `target` (rows read in backed mode)."""
    obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs
    obs = obs[["patient_id", "disease_status", "F_stage", "cell_type_broad"]].copy()
    obs["row"] = np.arange(len(obs))
    st = obs[~obs["disease_status"].isin(["Healthy control", "end stage"])].copy()
    st["y"] = (st["F_stage"] >= 3).astype(int)
    rng = np.random.default_rng(0)
    sel = {}
    for t in TYPES:
        s = st[st["cell_type_broad"].astype(str) == t]
        rows = []
        for p, g in s.groupby("patient_id", observed=True):
            if len(g) < MIN_N: continue
            r = g["row"].values
            rows.append(np.sort(rng.choice(r, CAP, replace=False)) if len(g) > CAP else r)
        sel[t] = np.concatenate(rows) if rows else np.array([], int)
    r = sel[target]
    q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"), backed="r")
    assert (q.obs_names == obs.index).all()
    rs = np.sort(r); X = sp.csr_matrix(q.X[rs])
    X = X[np.searchsorted(rs, r)].astype(np.float32).tocsr()  # back to 05's row order
    q.file.close()
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    X = (sp.diags((1e4 / lib).astype(np.float32)) @ X).tocsr(); X.data = np.log1p(X.data)
    o = obs.iloc[r]
    return X, st.loc[o.index, "y"].values, o["patient_id"].astype(str).values

def make_model(name, seed):
    if name == "LinearSVC":
        return CalibratedClassifierCV(LinearSVC(C=0.01, class_weight="balanced", dual=False, random_state=seed), cv=3)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=NJ,
                                      min_samples_leaf=2, random_state=seed)
    raise ValueError(name)

def hvg_idx(Xtr):
    a = ad.AnnData(Xtr); sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]

def prep_folds(X, y, g, seed):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed); folds = []
    for tr, te in cv.split(np.zeros(len(y)), y, g):
        assert not set(g[tr]) & set(g[te])
        idx = hvg_idx(X[tr]); s_ = StandardScaler().fit(X[tr][:, idx].toarray())
        Xtr = s_.transform(X[tr][:, idx].toarray()).astype(np.float32); Xte = s_.transform(X[te][:, idx].toarray()).astype(np.float32)
        np.clip(Xtr, -10, 10, out=Xtr); np.clip(Xte, -10, 10, out=Xte); folds.append((tr, te, Xtr, Xte))
    return folds

def patient_auc(model, rep_folds, y, g):
    """Mean nucleus prob per patient per repeat, averaged over repeats -> patient AUC (as in 05 'stats')."""
    pats = []
    for seed, folds in rep_folds:
        p = np.full(len(y), np.nan)
        for tr, te, Xtr, Xte in folds:
            p[te] = make_model(model, seed).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        pats.append(pd.Series(p).groupby(g).mean())
    ps = pd.concat(pats, axis=1).mean(1); yl = pd.Series(y).groupby(g).first().loc[ps.index]
    return roc_auc_score(yl.values, ps.values)

if MODE in ("time", "run"):
    ctype, model, nrep = sys.argv[3], sys.argv[4], int(sys.argv[5])
    X, y, g = build_one(ctype)
    log(f"{ctype}: {X.shape[0]} nuclei, {len(set(g))} patients, {int(pd.Series(y).groupby(g).first().sum())} advanced")
    rep_folds = [(s, prep_folds(X, y, g, s)) for s in range(nrep)]; del X
    log(f"folds prepared for {nrep} repeat(s)")
    t1 = time.time(); obs_auc = patient_auc(model, rep_folds, y, g); t_obs = time.time() - t1
    log(f"{ctype}/{model}: observed patient AUC ({nrep} repeat(s)) = {obs_auc:.4f}; one evaluation {t_obs:.1f}s")
    pats = pd.Series(y).groupby(g).first(); rng = np.random.default_rng(PERM_SEED)
    if MODE == "time":
        lab = pd.Series(rng.permutation(pats.values), index=pats.index); yp = lab.loc[g].values
        t1 = time.time(); a = patient_auc(model, rep_folds, yp, g)
        log(f"TIMING {ctype}/{model} nrep={nrep}: one permutation {time.time()-t1:.1f}s (null AUC {a:.3f})")
    else:
        nperm = int(sys.argv[6]); null = []; t1 = time.time()
        for i in range(nperm):
            lab = pd.Series(rng.permutation(pats.values), index=pats.index); yp = lab.loc[g].values
            null.append(patient_auc(model, rep_folds, yp, g))
            if (i + 1) % 10 == 0: log(f"  perm {i+1}/{nperm} ({(time.time()-t1)/(i+1):.1f}s each)")
        null = np.array(null)
        r = {"cell_type": ctype, "model": model, "n_repeats": nrep, "n_perm": nperm, "observed_auc": obs_auc,
             "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_q95": float(np.quantile(null, 0.95)),
             "n_null_ge_obs": int((null >= obs_auc).sum()),
             "p_perm": float((1 + (null >= obs_auc).sum()) / (1 + nperm)), "minutes": (time.time() - T0) / 60,
             "null": null.tolist()}
        json.dump(r, open(os.path.join(OUT, f"perm10_{slug(ctype)}_{model}.json"), "w"))
        log(f"{ctype}/{model}: p_perm={r['p_perm']:.4f} (null mean {r['null_mean']:.3f}, sd {r['null_sd']:.3f})")

if MODE == "combine":
    main = pd.read_csv(os.path.join(RES, "classifier_results.csv")).set_index(["cell_type", "model"])
    rows = []
    for ct, m in [("Hepatocyte", "RandomForest"), ("T/NK", "LinearSVC")]:
        r = json.load(open(os.path.join(OUT, f"perm10_{slug(ct)}_{m}.json"))); r.pop("null")
        r["patient_auc_main_3rep"] = main.loc[(ct, m), "patient_auc"]; rows.append(r)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(RES, "classifier_permutation.csv"), index=False)
    print(pd.DataFrame(rows).round(4).to_string())
log(f"done; peak RSS {PEAK[0]/1e9:.2f} GB")
