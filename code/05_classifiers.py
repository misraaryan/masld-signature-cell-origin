"""
05_classifiers.py - Comparison 2: which cell type's transcriptome best separates mild (F0-2) from
advanced (F3-4) MASLD fibrosis, and which classifier does it best? (GSE202379, 38 staged patients)

Design (no patient leakage):
- Nuclei per broad cell type; cap 300 nuclei per patient (random, seed 0); patients with <20 nuclei
  of that type are dropped. Label = patient's fibrosis class (0 mild F0-2, 1 advanced F3-4).
- Raw counts from qc_filtered.h5ad (same nuclei/order as atlas.h5ad); per-nucleus normalize_total(1e4)
  + log1p (row-wise, no information shared across nuclei).
- StratifiedGroupKFold(5, groups=patient), repeated 3x (seeds 0,1,2). Inside each training fold only:
  top 2,000 HVGs (scanpy 'seurat' dispersion on training nuclei) -> StandardScaler (fit on train).
- Classifiers: LR (L2, balanced), LinearSVC+CalibratedClassifierCV, RF (300 trees, balanced),
  XGBoost (hist, scale_pos_weight), KNN (k=15 on 50 PCs fit in fold), MLP (128 units, early stopping).
- Metrics: nucleus-level balanced accuracy and macro-F1 (threshold 0.5); PATIENT-level AUC from the
  mean predicted probability per test patient (headline). Patient scores are averaged over the 3 repeats;
  95% CI by 1,000 bootstrap resamples of patients.
- Friedman test of classifiers across cell types (blocks), Nemenyi post hoc, CD diagram.
- Mode "perm": for the best classifier per cell type, patient-label permutation test (default 200
  permutations, 1 repeat of 5-fold CV; the observed AUC is recomputed with the same protocol).
  CV partitions (seed 0, from the observed labels) and the in-fold HVG/scaling, which do not use labels,
  are fixed and reused; only the classifier is refit on permuted patient labels.
Usage: python -I 05_classifiers.py <results_dir> cv|perm|stats [n_perm]
"""
import sys, os, time, json, threading, warnings
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, psutil
import scipy.sparse as sp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
RES, MODE = sys.argv[1], sys.argv[2]
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 200
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
OUT = os.path.join(RES, "classifiers"); os.makedirs(OUT, exist_ok=True)
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
MODELS = ["LogReg", "LinearSVC", "RandomForest", "XGBoost", "KNN", "MLP"]
CAP, MIN_N, N_HVG, SEEDS, NJ = 300, 20, 2000, (0, 1, 2), 6

proc = psutil.Process(); PEAK = [0]
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_watch, daemon=True).start()
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [mem {proc.memory_info().rss/1e9:.2f}/peak {PEAK[0]/1e9:.2f} GB] {msg}", flush=True)

def slug(t): return t.replace("/", "_")

# ---------------------------------------------------------------------------------------------
def build_datasets():
    """Select capped nuclei per cell type; return dict type -> (X log-norm csr, y, groups, var_names)."""
    obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs
    obs = obs[["patient_id", "disease_status", "F_stage", "cell_type_broad"]].copy()
    obs["row"] = np.arange(len(obs))
    st = obs[~obs["disease_status"].isin(["Healthy control", "end stage"])].copy()
    st["y"] = (st["F_stage"] >= 3).astype(int)
    rng = np.random.default_rng(0)
    sel, counts = {}, []
    for t in TYPES:
        s = st[st["cell_type_broad"].astype(str) == t]
        rows, kept_pat = [], []
        for p, g in s.groupby("patient_id", observed=True):
            n = len(g)
            counts.append({"cell_type": t, "patient_id": p, "n_available": n,
                           "n_used": 0 if n < MIN_N else min(n, CAP), "label": int(g["y"].iloc[0])})
            if n < MIN_N: continue
            r = g["row"].values
            rows.append(np.sort(rng.choice(r, CAP, replace=False)) if n > CAP else r)
            kept_pat.append(p)
        sel[t] = np.concatenate(rows) if rows else np.array([], int)
    cnt = pd.DataFrame(counts)
    cnt.to_csv(os.path.join(OUT, "nuclei_per_patient_per_celltype.csv"), index=False)
    summ = cnt.groupby("cell_type").apply(lambda d: pd.Series({
        "patients_total": len(d), "patients_kept": int((d.n_used > 0).sum()),
        "kept_mild": int(((d.n_used > 0) & (d.label == 0)).sum()),
        "kept_adv": int(((d.n_used > 0) & (d.label == 1)).sum()),
        "nuclei_used": int(d.n_used.sum()), "median_available": float(d.n_available.median())}))
    summ.to_csv(os.path.join(OUT, "celltype_eligibility.csv"))
    log("eligibility:\n" + summ.to_string())

    q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"))
    assert (q.obs_names == obs.index).all(), "atlas / qc_filtered order mismatch"
    data = {}
    for t in TYPES:
        if summ.loc[t, "patients_kept"] < 10 or summ.loc[t, "kept_mild"] < 3 or summ.loc[t, "kept_adv"] < 3:
            log(f"SKIP {t}: too few eligible patients"); continue
        r = sel[t]
        X = q.X[r].astype(np.float32).tocsr()
        lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
        X = sp.diags((1e4 / lib).astype(np.float32)) @ X
        X.data = np.log1p(X.data)
        o = obs.iloc[r]
        data[t] = (X.tocsr(), st.loc[o.index, "y"].values, o["patient_id"].astype(str).values)
    var = q.var_names.copy(); del q
    log("datasets built: " + ", ".join(f"{t}={d[0].shape[0]}" for t, d in data.items()))
    return data, var, summ

def make_model(name, seed, ytr):
    pos = max(ytr.sum(), 1); neg = len(ytr) - ytr.sum()
    if name == "LogReg":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
    if name == "LinearSVC":
        return CalibratedClassifierCV(LinearSVC(C=0.01, class_weight="balanced", dual=False, random_state=seed), cv=3)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=NJ,
                                      min_samples_leaf=2, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", scale_pos_weight=neg / pos, n_jobs=NJ, random_state=seed,
                             eval_metric="logloss", verbosity=0)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=15, n_jobs=NJ)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200, random_state=seed)
    raise ValueError(name)

def hvg_idx(Xtr):
    a = ad.AnnData(Xtr)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]

def prep_folds(X, y, g, seed):
    """Grouped stratified split + in-fold HVG selection and scaling (both label-free given the split)."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for tr, te in cv.split(np.zeros(len(y)), y, g):
        assert not set(g[tr]) & set(g[te]), "patient leakage"
        idx = hvg_idx(X[tr])
        sc_ = StandardScaler().fit(X[tr][:, idx].toarray())
        Xtr = sc_.transform(X[tr][:, idx].toarray()).astype(np.float32)
        Xte = sc_.transform(X[te][:, idx].toarray()).astype(np.float32)
        np.clip(Xtr, -10, 10, out=Xtr); np.clip(Xte, -10, 10, out=Xte)
        folds.append((tr, te, Xtr, Xte))
    return folds

def run_cv(X, y, g, models, seed, fold_cache=None, folds=None):
    """One repeat of 5-fold grouped CV; returns dict model -> nucleus-level prob array.
    If `folds` is given (permutation test), the partitions and fold features are reused and only
    the classifier is refit on the (permuted) labels y."""
    if folds is None:
        folds = prep_folds(X, y, g, seed)
    probs = {m: np.full(len(y), np.nan) for m in models}
    for tr, te, Xtr, Xte in folds:
        for m in models:
            t0 = time.time()
            if m == "KNN":
                pca = PCA(n_components=50, random_state=seed).fit(Xtr)
                clf = make_model(m, seed, y[tr]).fit(pca.transform(Xtr), y[tr])
                probs[m][te] = clf.predict_proba(pca.transform(Xte))[:, 1]
            else:
                clf = make_model(m, seed, y[tr]).fit(Xtr, y[tr])
                probs[m][te] = clf.predict_proba(Xte)[:, 1]
            if fold_cache is not None: fold_cache.setdefault(m, []).append(time.time() - t0)
    return probs

def patient_scores(p, y, g):
    d = pd.DataFrame({"g": g, "y": y, "p": p}).groupby("g").agg(y=("y", "first"), p=("p", "mean"), n=("p", "size"))
    return d

# ---------------------------------------------------------------------------------------------
if MODE == "cv":
    data, var, summ = build_datasets()
    for t, (X, y, g) in data.items():
        fn = os.path.join(OUT, f"cv_{slug(t)}.json")
        if os.path.exists(fn):
            log(f"{t}: already done, skipping"); continue
        log(f"{t}: {X.shape[0]} nuclei, {len(set(g))} patients ({y.mean():.2f} nuclei advanced)")
        times, rec, predrows = {}, [], []
        rep_pat = {m: [] for m in MODELS}
        for seed in SEEDS:
            probs = run_cv(X, y, g, MODELS, seed, times)
            for m in MODELS:
                p = probs[m]; ps = patient_scores(p, y, g)
                rec.append({"cell_type": t, "model": m, "repeat": seed,
                            "bal_acc": balanced_accuracy_score(y, p >= 0.5),
                            "macro_f1": f1_score(y, p >= 0.5, average="macro"),
                            "nucleus_auc": roc_auc_score(y, p),
                            "patient_auc": roc_auc_score(ps.y, ps.p)})
                rep_pat[m].append(ps["p"])
                for pid, r in ps.iterrows():
                    predrows.append({"cell_type": t, "model": m, "repeat": seed, "patient_id": pid,
                                     "label": int(r.y), "n_nuclei": int(r.n), "mean_prob": r.p})
            log(f"{t} repeat {seed} done: " + ", ".join(
                f"{r['model']}={r['patient_auc']:.2f}" for r in rec if r["repeat"] == seed))
        json.dump({"records": rec, "pred": predrows,
                   "fit_seconds": {m: float(np.sum(v)) for m, v in times.items()}}, open(fn, "w"))
        log(f"{t}: saved; fit seconds " + json.dumps({m: round(float(np.sum(v))) for m, v in times.items()}))
    MODE = "stats"

if MODE == "stats":
    import scikit_posthocs as sph
    from scipy.stats import friedmanchisquare
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    recs, preds, fits = [], [], {}
    for t in TYPES:
        fn = os.path.join(OUT, f"cv_{slug(t)}.json")
        if os.path.exists(fn):
            j = json.load(open(fn)); recs += j["records"]; preds += j["pred"]; fits[t] = j["fit_seconds"]
    R, P = pd.DataFrame(recs), pd.DataFrame(preds)
    P.to_csv(os.path.join(RES, "classifier_patient_predictions.csv"), index=False)
    rng = np.random.default_rng(0)
    rows = []
    for (t, m), d in R.groupby(["cell_type", "model"]):
        pp = P[(P.cell_type == t) & (P.model == m)].groupby("patient_id").agg(y=("label", "first"), p=("mean_prob", "mean"))
        auc = roc_auc_score(pp.y, pp.p)
        boots = []
        yv, pv = pp.y.values, pp.p.values
        for _ in range(1000):
            i = rng.integers(0, len(yv), len(yv))
            if yv[i].min() != yv[i].max(): boots.append(roc_auc_score(yv[i], pv[i]))
        rows.append({"cell_type": t, "model": m, "n_patients": len(pp),
                     "patient_auc": auc, "auc_ci_low": np.percentile(boots, 2.5), "auc_ci_high": np.percentile(boots, 97.5),
                     "patient_auc_repeat_mean": d.patient_auc.mean(), "patient_auc_repeat_sd": d.patient_auc.std(),
                     "nucleus_bal_acc": d.bal_acc.mean(), "nucleus_bal_acc_sd": d.bal_acc.std(),
                     "nucleus_macro_f1": d.macro_f1.mean(), "nucleus_auc": d.nucleus_auc.mean(),
                     "fit_seconds_total": fits.get(t, {}).get(m, np.nan)})
    T = pd.DataFrame(rows).round(4)
    T.to_csv(os.path.join(RES, "classifier_results.csv"), index=False)
    print(T.to_string())
    M = T.pivot(index="model", columns="cell_type", values="patient_auc").reindex(MODELS)
    fig, ax = plt.subplots(figsize=(1.1 * M.shape[1] + 2, 3.8))
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=0.2, vmax=0.8 if M.values.max() <= 0.8 else 1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=8)
    plt.colorbar(im, ax=ax, label="Patient-level AUC"); ax.set_title("Mild (F0-2) vs advanced (F3-4), grouped 5-fold CV x3", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_classifier_auc_heatmap.png"), dpi=300); plt.close(fig)
    B = M.T  # blocks = cell types, groups = models
    if B.shape[0] >= 3:
        fr = friedmanchisquare(*[B[c].values for c in B.columns])
        nem = sph.posthoc_nemenyi_friedman(B.values); nem.index = nem.columns = B.columns
        nem.to_csv(os.path.join(RES, "classifier_nemenyi.csv"))
        ranks = B.rank(axis=1, ascending=False).mean()
        json.dump({"friedman_chi2": fr.statistic, "friedman_p": fr.pvalue, "n_blocks": B.shape[0],
                   "mean_rank": ranks.to_dict()}, open(os.path.join(RES, "classifier_friedman.json"), "w"), indent=1)
        print(f"Friedman chi2={fr.statistic:.3f} p={fr.pvalue:.4f}; mean ranks:", ranks.round(2).to_dict())
        try:
            fig, ax = plt.subplots(figsize=(6, 2.2))
            sph.critical_difference_diagram(ranks, nem, ax=ax)
            ax.set_title("Mean rank of classifiers across cell types (Nemenyi)", fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_classifier_cd_diagram.png"), dpi=300); plt.close(fig)
        except Exception as e:
            print("CD diagram failed:", e)

if MODE == "perm":
    T = pd.read_csv(os.path.join(RES, "classifier_results.csv"))
    best = T.loc[T.groupby("cell_type")["patient_auc"].idxmax(), ["cell_type", "model", "patient_auc"]]
    data, var, summ = build_datasets()
    out = []
    for _, b in best.iterrows():
        t, m = b.cell_type, b.model
        fn = os.path.join(OUT, f"perm_{slug(t)}.json")
        if os.path.exists(fn):
            out.append(json.load(open(fn))); continue
        X, y, g = data[t]
        t0 = time.time()
        folds = prep_folds(X, y, g, 0)  # partitions fixed from observed labels (seed 0), reused for all permutations
        t1 = time.time()
        p = run_cv(X, y, g, [m], 0, folds=folds)[m]; ps = patient_scores(p, y, g); obs_auc = roc_auc_score(ps.y, ps.p)
        per_run = time.time() - t1
        n_perm = NPERM
        log(f"{t}/{m}: observed AUC (1 repeat) {obs_auc:.3f}; {per_run:.0f}s per CV run -> {n_perm} perms ~{per_run*n_perm/60:.0f} min")
        pats = pd.Series(y, index=g).groupby(level=0).first()
        rng = np.random.default_rng(123)
        null = []
        for i in range(n_perm):
            lab = pd.Series(rng.permutation(pats.values), index=pats.index)
            yp = lab.loc[g].values
            pp = run_cv(X, yp, g, [m], 0, folds=folds)[m]; pps = patient_scores(pp, yp, g)
            null.append(roc_auc_score(pps.y, pps.p))
            if (i + 1) % 20 == 0: log(f"  {t} perm {i+1}/{n_perm}")
        null = np.array(null)
        r = {"cell_type": t, "model": m, "patient_auc_main": float(b.patient_auc), "observed_auc_1rep": obs_auc,
             "n_perm": n_perm, "null_mean": float(null.mean()), "null_sd": float(null.std()),
             "p_perm": float((1 + (null >= obs_auc).sum()) / (1 + n_perm)), "minutes": (time.time() - t0) / 60,
             "null": null.tolist()}
        json.dump(r, open(fn, "w")); out.append(r)
        log(f"{t}/{m}: p_perm={r['p_perm']:.4f}")
    pd.DataFrame([{k: v for k, v in r.items() if k != "null"} for r in out]).round(4).to_csv(
        os.path.join(RES, "classifier_permutation.csv"), index=False)

log(f"finished mode={MODE}; peak RSS {PEAK[0]/1e9:.2f} GB")
