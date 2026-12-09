"""
13_ambient_power_and_maxperm.py - revision step 3 (statistical honesty).

mode 'ambient' (GSE202379, staged pseudobulk from 06, scoring exactly as in 07: log-CPM, z across patients, signed mean):
 (a) power-matched check of the native-gene scores: for every signature x cell type with >= 3 native genes, 1,000
     random subsets of the signature's full gene list with the SAME size as the native list (and, separately, of its
     non-native genes) are scored; we report the fraction with Spearman p < 0.05 vs F and their median rho, next to
     the native-gene and all-gene rho. Native scores with < 3 genes are not reported.
 (b) hepatocyte all-gene score vs F: partial Spearman correlation adjusting for each patient's cholangiocyte +
     stellate nucleus fraction (and, as a second covariate choice, UMI fraction), rank-residual method, t-test df n-3.
mode 'maxperm' (classifier family-wise test; same nuclei, preprocessing and models as 05, 1 CV repeat, seed 0):
 (d) first, per cell type, RandomForest on the signature genes only (Govaere + Moylan union) vs on in-fold HVGs
     (patient AUC, 3 repeats as in 05);
 (c) observed max patient-level AUC over all 6 models x 6 cell types (1 repeat), then patient labels are permuted
     across the 38 staged patients (one permutation shared by all cell types, so the dependence between the 36
     combinations is kept), every combination is refit on fixed folds (as in 10) and the MAX AUC is recorded.
     Sequential Monte-Carlo stopping (Besag & Clifford 1991): stop at h = 10 null maxima >= observed, or n_max
     permutations, or the time budget; p = h / k if stopped at h, else (1 + #>=) / (1 + k). Progress is saved after
     every permutation (restartable).
mode 'combine': write classifier_maxperm.csv from the saved progress.
Outputs (results/revision/): ambient_power_matched.csv, hepatocyte_partial_spearman.csv, classifier_sig_vs_hvg_rf.csv,
classifier_maxperm_progress.json, classifier_maxperm.csv
Usage: python -I 13_ambient_power_and_maxperm.py <results_dir> ambient
       python -I 13_ambient_power_and_maxperm.py <results_dir> maxperm [n_max=100] [hours=3]
       python -I 13_ambient_power_and_maxperm.py <results_dir> combine
"""
import sys, os, time, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, t as tdist
from revision_common import TYPES, ALLT, CS, SEED, SIGORDER, slug, map_signatures, load_cache, PROC

warnings.filterwarnings("ignore")
RES, MODE = sys.argv[1], sys.argv[2]; OUT = os.path.join(RES, "revision"); PBD = os.path.join(RES, "pseudobulk")
PB_TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast"]
T0 = time.time()
def log(m): print(f"[{time.time()-T0:7.0f}s] {m}", flush=True)
pd.set_option("display.width", 250)


def load_pb(t):
    c = pd.read_csv(os.path.join(PBD, f"pb_counts_staged_{slug(t)}.csv.gz"), index_col=0)
    m = pd.read_csv(os.path.join(PBD, f"pb_meta_staged_{slug(t)}.csv"), index_col=0)
    c.index = c.index.astype(str); m.index = m.index.astype(str)
    return c, m.loc[c.index]
def logcpm(c): return np.log2(c.div(c.sum(1), axis=0) * 1e6 + 1)
def score(L, gs, sg):
    gs = [g for g in gs if g in L.columns and L[g].std() > 0]
    if not gs: return None, 0
    Z = (L[gs] - L[gs].mean()) / L[gs].std()
    return (Z * pd.Series({g: sg[g] for g in gs})).mean(1), len(gs)
def partial_spearman(x, y, z):
    rx, ry = rankdata(x), rankdata(y); Z = np.column_stack([np.ones(len(z)), rankdata(z)])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]; ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]; n = len(x); tt = r * np.sqrt((n - 3) / (1 - r ** 2))
    return r, 2 * tdist.sf(abs(tt), n - 3)


if MODE == "ambient":
    A = pd.read_csv(os.path.join(RES, "signature_localisation", "all_genes_mean_expr_by_celltype.csv.gz"), index_col=0)
    TOP = A["top_type"]; sig_genes, sign = map_signatures(A.index)
    rng = np.random.default_rng(SEED); rows = []
    for s in SIGORDER:
        for t in PB_TYPES:
            c, m = load_pb(t); L = logcpm(c)
            usable = [g for g in sig_genes[s] if g in L.columns and L[g].std() > 0]
            native = [g for g in usable if TOP[g] == t]; nonnat = [g for g in usable if TOP[g] != t]
            sc_all, n_all = score(L, usable, sign[s]); r_all, p_all = spearmanr(m.F_stage, sc_all)
            r = {"signature": s, "cell_type": t, "patients": len(m), "n_all": n_all, "rho_all": r_all, "p_all": p_all,
                 "n_native": len(native)}
            if len(native) < 3:
                r["note"] = "native < 3 genes: not reported"; rows.append(r); continue
            sc_n, _ = score(L, native, sign[s]); r["rho_native"], r["p_native"] = spearmanr(m.F_stage, sc_n)
            for lab, pool in (("allgenes", usable), ("nonnative", nonnat)):
                if len(pool) < len(native): continue
                rr, pp = [], []
                for _ in range(1000):
                    sub = list(rng.choice(pool, len(native), replace=False)); sc_, _ = score(L, sub, sign[s])
                    a, b = spearmanr(m.F_stage, sc_); rr.append(a); pp.append(b)
                rr, pp = np.array(rr), np.array(pp)
                r.update({f"rand_{lab}_frac_p05": (pp < 0.05).mean(), f"rand_{lab}_median_rho": np.median(rr),
                          f"rand_{lab}_rho_q05": np.quantile(rr, 0.05), f"rand_{lab}_rho_q95": np.quantile(rr, 0.95),
                          f"native_rho_percentile_in_rand_{lab}": (rr <= r["rho_native"]).mean()})
            rows.append(r)
    AP = pd.DataFrame(rows); AP.round(4).to_csv(os.path.join(OUT, "ambient_power_matched.csv"), index=False)
    log("POWER-MATCHED\n" + AP.round(3).to_string())
    # (b) partial Spearman for hepatocyte all-gene scores
    d = load_cache(RES, "GSE202379"); nn = pd.DataFrame(d["nn"], index=d["donors"], columns=ALLT)
    umi = pd.DataFrame(d["C"].sum(2), index=d["donors"], columns=ALLT)
    csn = (nn[CS].sum(1) / nn.sum(1)); csu = (umi[CS].sum(1) / umi.sum(1))
    c, m = load_pb("Hepatocyte"); L = logcpm(c); prow = []
    for s in SIGORDER:
        sc_, n_ = score(L, sig_genes[s], sign[s]); F = m.F_stage.values
        r0, p0 = spearmanr(F, sc_)
        r1, p1 = partial_spearman(sc_.values, F, csn.loc[m.index].values)
        r2, p2 = partial_spearman(sc_.values, F, csu.loc[m.index].values)
        rc, pc = spearmanr(F, csn.loc[m.index].values); rs, ps = spearmanr(sc_.values, csn.loc[m.index].values)
        prow.append({"signature": s, "patients": len(m), "n_genes": n_, "rho_score_F": r0, "p_score_F": p0,
                     "partial_rho_adj_cs_nucleus_frac": r1, "p_partial_nucleus": p1,
                     "partial_rho_adj_cs_umi_frac": r2, "p_partial_umi": p2,
                     "rho_F_vs_cs_nucleus_frac": rc, "p_F_vs_cs": pc, "rho_score_vs_cs_nucleus_frac": rs, "p_score_vs_cs": ps,
                     "cs_nucleus_frac_median": csn.loc[m.index].median(), "cs_nucleus_frac_range": f"{csn.loc[m.index].min():.3f}-{csn.loc[m.index].max():.3f}"})
    PS = pd.DataFrame(prow); PS.round(4).to_csv(os.path.join(OUT, "hepatocyte_partial_spearman.csv"), index=False)
    log("PARTIAL SPEARMAN (hepatocyte all-gene score vs F | chol+stellate fraction)\n" + PS.round(3).to_string())

if MODE in ("maxperm", "sigperm", "paired"):
    import anndata as ad, scanpy as sc, scipy.sparse as sp
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    HOURS = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
    MODELS = ["LogReg", "LinearSVC", "RandomForest", "XGBoost", "KNN", "MLP"]
    CAP, MIN_N, N_HVG, H_STOP = 300, 20, 2000, 10
    NJ = int(os.environ.get("NJ", "6"))

    def make_model(name, seed, ytr):   # verbatim settings from 05
        pos = max(ytr.sum(), 1); neg = len(ytr) - ytr.sum()
        if name == "LogReg": return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
        if name == "LinearSVC": return CalibratedClassifierCV(LinearSVC(C=0.01, class_weight="balanced", dual=False, random_state=seed), cv=3)
        if name == "RandomForest": return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=NJ, min_samples_leaf=2, random_state=seed)
        if name == "XGBoost": return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                                                   tree_method="hist", scale_pos_weight=neg / pos, n_jobs=NJ, random_state=seed, eval_metric="logloss", verbosity=0)
        if name == "KNN": return KNeighborsClassifier(n_neighbors=15, n_jobs=NJ)
        if name == "MLP": return MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200, random_state=seed)

    # ---- datasets: exact replica of 05.build_datasets() selection (same seed-0 rng stream over all 7 types) ----
    obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[["patient_id", "disease_status", "F_stage", "cell_type_broad"]].copy()
    obs["row"] = np.arange(len(obs))
    st = obs[~obs["disease_status"].isin(["Healthy control", "end stage"])].copy(); st["y"] = (st["F_stage"] >= 3).astype(int)
    rng = np.random.default_rng(0); sel = {}
    for t in TYPES:
        s_ = st[st["cell_type_broad"].astype(str) == t]; rows = []
        for p, g in s_.groupby("patient_id", observed=True):
            if len(g) < MIN_N: continue
            r = g["row"].values; rows.append(np.sort(rng.choice(r, CAP, replace=False)) if len(g) > CAP else r)
        sel[t] = np.concatenate(rows) if rows else np.array([], int)
    q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"), backed="r"); assert (q.obs_names == obs.index).all()
    var = pd.Index(q.var_names); sig_genes, _ = map_signatures(var)
    SIGU = sorted(set(sig_genes["Govaere2020"]) | set(sig_genes["Moylan2014"])); sig_ix = var.get_indexer(SIGU)
    DATA = {}
    for t in PB_TYPES:
        r = sel[t]; rs = np.sort(r); X = sp.csr_matrix(q.X[rs]); X = X[np.searchsorted(rs, r)].astype(np.float32).tocsr()
        lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
        X = (sp.diags((1e4 / lib).astype(np.float32)) @ X).tocsr(); X.data = np.log1p(X.data)
        o = obs.iloc[r]; DATA[t] = (X, st.loc[o.index, "y"].values, o["patient_id"].astype(str).values)
    q.file.close(); log("datasets: " + ", ".join(f"{t}={d[0].shape[0]} nuclei/{len(set(d[2]))} pts" for t, d in DATA.items()))

    def prep_folds(X, y, g, seed, cols=None):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed); folds = []
        for tr, te in cv.split(np.zeros(len(y)), y, g):
            assert not set(g[tr]) & set(g[te])
            if cols is None:
                a = ad.AnnData(X[tr]); sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat"); idx = np.where(a.var["highly_variable"].values)[0]
            else: idx = cols
            s_ = StandardScaler().fit(X[tr][:, idx].toarray())
            Xtr = s_.transform(X[tr][:, idx].toarray()).astype(np.float32); Xte = s_.transform(X[te][:, idx].toarray()).astype(np.float32)
            np.clip(Xtr, -10, 10, out=Xtr); np.clip(Xte, -10, 10, out=Xte); folds.append((tr, te, Xtr, Xte))
        return folds

    def fit_probs(m, folds, y, seed):
        p = np.full(len(y), np.nan)
        for tr, te, Xtr, Xte in folds:
            if m == "KNN":
                pca = PCA(n_components=50, random_state=seed).fit(Xtr)
                p[te] = make_model(m, seed, y[tr]).fit(pca.transform(Xtr), y[tr]).predict_proba(pca.transform(Xte))[:, 1]
            else:
                p[te] = make_model(m, seed, y[tr]).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        return p

    def pauc(plist, y, g):
        ps = pd.concat([pd.Series(p).groupby(g).mean() for p in plist], axis=1).mean(1)
        return roc_auc_score(pd.Series(y).groupby(g).first().loc[ps.index].values, ps.values)

    # ---- (d) signature-gene RF vs HVG RF ----
    fn_d = os.path.join(OUT, "classifier_sig_vs_hvg_rf.csv")
    if not os.path.exists(fn_d):
        main = pd.read_csv(os.path.join(RES, "classifier_results.csv")).set_index(["cell_type", "model"]); drows = []
        for t, (X, y, g) in DATA.items():
            pl = [fit_probs("RandomForest", prep_folds(X, y, g, s, cols=sig_ix), y, s) for s in (0, 1, 2)]
            drows.append({"cell_type": t, "patients": len(set(g)), "n_signature_genes": len(SIGU),
                          "rf_signature_genes_patient_auc_3rep": pauc(pl, y, g),
                          "rf_hvg2000_patient_auc_3rep_(05)": main.loc[(t, "RandomForest"), "patient_auc"],
                          "best_model_any_(05)": main.loc[t].patient_auc.idxmax(), "best_auc_any_(05)": main.loc[t].patient_auc.max()})
            log(f"sig-RF {t}: {drows[-1]['rf_signature_genes_patient_auc_3rep']:.3f} vs HVG-RF {drows[-1]['rf_hvg2000_patient_auc_3rep_(05)']:.3f}")
        pd.DataFrame(drows).round(4).to_csv(fn_d, index=False)

    if MODE == "paired":
        # paired patient bootstrap of AUC(signature-gene RF) - AUC(HVG RF), both 3-repeat patient probabilities
        # (repeat seeds 0,1,2, same folds and nuclei as 05; HVG-RF probabilities from 05's classifier_patient_predictions.csv)
        HV = pd.read_csv(os.path.join(RES, "classifier_patient_predictions.csv"))
        HV = HV[HV.model == "RandomForest"]; prow, pout = [], []
        for t, (X, y, g) in DATA.items():
            pl = [fit_probs("RandomForest", prep_folds(X, y, g, s, cols=sig_ix), y, s) for s in (0, 1, 2)]
            ps = pd.concat([pd.Series(p).groupby(g).mean() for p in pl], axis=1).mean(1)
            hv = HV[HV.cell_type == t].groupby("patient_id").mean_prob.mean().loc[ps.index]
            yl = pd.Series(y).groupby(g).first().loc[ps.index].values
            a_s, a_h = roc_auc_score(yl, ps.values), roc_auc_score(yl, hv.values)
            br = np.random.default_rng(0); dif = []
            for _ in range(1000):
                ii = br.integers(0, len(ps), len(ps))
                if len(set(yl[ii])) == 2: dif.append(roc_auc_score(yl[ii], ps.values[ii]) - roc_auc_score(yl[ii], hv.values[ii]))
            dif = np.array(dif)
            prow.append({"cell_type": t, "patients": len(ps), "auc_signature_rf": a_s, "auc_hvg_rf": a_h, "diff": a_s - a_h,
                         "boot_mean_diff": dif.mean(), "ci_low": np.percentile(dif, 2.5), "ci_high": np.percentile(dif, 97.5),
                         "frac_boot_diff_lt_0": (dif < 0).mean(), "n_boot": len(dif)})
            pout += [{"cell_type": t, "patient_id": p, "label": int(l), "prob_signature_rf_3rep": a, "prob_hvg_rf_3rep": b}
                     for p, l, a, b in zip(ps.index, yl, ps.values, hv.values)]
            log(f"paired {t}: sig {a_s:.3f} vs HVG {a_h:.3f}; diff CI [{prow[-1]['ci_low']:.3f}, {prow[-1]['ci_high']:.3f}], P(<0)={prow[-1]['frac_boot_diff_lt_0']:.3f}")
        pd.DataFrame(prow).round(4).to_csv(os.path.join(OUT, "classifier_sig_vs_hvg_paired_bootstrap.csv"), index=False)
        pd.DataFrame(pout).round(5).to_csv(os.path.join(OUT, "classifier_sig_vs_hvg_patient_probs.csv"), index=False)
        MODE = "done"
    if MODE == "sigperm":
        # (d') permutation test of the signature-gene RF: 1 repeat, fixed folds (seed 0), patient labels permuted
        # across the 38 staged patients (shared across cell types); per-type p and max-over-6-types family-wise p.
        # Signature genes come from external bulk cohorts (fixed feature set): no in-fold feature selection, no leakage.
        NP = NMAX; NREP = int(os.environ.get("NREP", "1")); tbudget = HOURS * 3600
        SF = {t: [prep_folds(X, y, g, s, cols=sig_ix) for s in range(NREP)] for t, (X, y, g) in DATA.items()}
        Y = {t: d[1] for t, d in DATA.items()}; GR = {t: d[2] for t, d in DATA.items()}
        pat_y = pd.concat([pd.Series(Y[t]).groupby(GR[t]).first() for t in SF]).groupby(level=0).first()
        def sig_aucs(lab):
            return {t: pauc([fit_probs("RandomForest", SF[t][s], lab.loc[GR[t]].values, s) for s in range(NREP)],
                            lab.loc[GR[t]].values, GR[t]) for t in SF}
        fn_b = os.path.join(OUT, "classifier_sig_rf_3rep_bootstrap.csv")
        if not os.path.exists(fn_b):   # 3-repeat patient AUC with 1,000-resample patient bootstrap 95% CI (as in 05)
            brow = []
            for t, (X, y, g) in DATA.items():
                pl = [fit_probs("RandomForest", prep_folds(X, y, g, s, cols=sig_ix), y, s) for s in (0, 1, 2)]
                ps = pd.concat([pd.Series(p).groupby(g).mean() for p in pl], axis=1).mean(1)
                yl = pd.Series(y).groupby(g).first().loc[ps.index].values; br = np.random.default_rng(0); bs = []
                for _ in range(1000):
                    ii = br.integers(0, len(ps), len(ps))
                    if len(set(yl[ii])) == 2: bs.append(roc_auc_score(yl[ii], ps.values[ii]))
                brow.append({"cell_type": t, "patients": len(ps), "auc_3rep": roc_auc_score(yl, ps.values),
                             "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
                log(f"3-rep sig-RF {t}: {brow[-1]['auc_3rep']:.3f} [{brow[-1]['ci_low']:.3f}, {brow[-1]['ci_high']:.3f}]")
            pd.DataFrame(brow).round(4).to_csv(fn_b, index=False)
        obs1 = sig_aucs(pat_y); log(f"sig-RF observed ({NREP} repeat(s)): " + json.dumps({k: round(v, 3) for k, v in obs1.items()}))
        prng = np.random.default_rng(0); NUL = []; tp = time.time()
        for i in range(NP):
            NUL.append(sig_aucs(pd.Series(pat_y.values[prng.permutation(len(pat_y))], index=pat_y.index)))
            if (i + 1) % 5 == 0: log(f"  sig-RF perm {i+1}/{NP} ({(time.time()-tp)/(i+1):.1f}s each)")
            if time.time() - tp > tbudget: log(f"time budget reached after {i+1} permutations"); break
        NUL = pd.DataFrame(NUL); NP = len(NUL); mx = NUL.max(1); rows = []
        for t in SF:
            rows.append({"cell_type": t, "n_repeats": NREP, "observed_auc": obs1[t], "null_mean": NUL[t].mean(), "null_q95": NUL[t].quantile(0.95),
                         "p_per_type": (1 + (NUL[t] >= obs1[t]).sum()) / (1 + NP),
                         "p_familywise_max6": (1 + (mx >= obs1[t]).sum()) / (1 + NP), "n_perm": NP,
                         "null_max6_mean": mx.mean(), "null_max6_q95": mx.quantile(0.95)})
        SR = pd.DataFrame(rows); SR.round(4).to_csv(os.path.join(OUT, "classifier_sig_rf_permutation.csv"), index=False)
        NUL.round(4).to_csv(os.path.join(OUT, "classifier_sig_rf_permutation_null.csv"), index=False)
        log("SIG-RF PERMUTATION\n" + SR.round(3).to_string()); MODE = "done"
    if MODE == "maxperm":
        # ---- (c) max-statistic permutation ----
        FOLDS = {t: prep_folds(X, y, g, 0) for t, (X, y, g) in DATA.items()}
        Y = {t: d[1] for t, d in DATA.items()}; GR = {t: d[2] for t, d in DATA.items()}
        del DATA; log("folds prepared (seed 0)")
        pat_y = pd.concat([pd.Series(Y[t]).groupby(GR[t]).first() for t in FOLDS]).groupby(level=0).first()
        log(f"staged patients in any dataset: {len(pat_y)} ({int(pat_y.sum())} advanced)")
        def all_aucs(lab):
            res = {}
            for t in FOLDS:
                y = lab.loc[GR[t]].values
                for m in MODELS: res[f"{t}|{m}"] = pauc([fit_probs(m, FOLDS[t], y, 0)], y, GR[t])
            return res
        fn_p = os.path.join(OUT, "classifier_maxperm_progress.json")
        if os.path.exists(fn_p):
            prog = json.load(open(fn_p)); log(f"resuming: {len(prog['null_max'])} permutations done")
        else:
            t1 = time.time(); obs_auc = all_aucs(pat_y)
            prog = {"observed": obs_auc, "obs_max": max(obs_auc.values()), "obs_argmax": max(obs_auc, key=obs_auc.get),
                    "null_max": [], "null_argmax": [], "sec_per_perm": time.time() - t1}
            json.dump(prog, open(fn_p, "w")); log(f"observed max AUC (1 repeat) = {prog['obs_max']:.4f} ({prog['obs_argmax']}); {prog['sec_per_perm']:.0f}s")
        prng = np.random.default_rng(PERM := 0)
        for _ in range(len(prog["null_max"])): prng.permutation(len(pat_y))   # advance stream on resume
        tstart = time.time()
        while len(prog["null_max"]) < NMAX and sum(v >= prog["obs_max"] for v in prog["null_max"]) < H_STOP \
                and (time.time() - tstart) / 3600 < HOURS:
            lab = pd.Series(pat_y.values[prng.permutation(len(pat_y))], index=pat_y.index)
            t1 = time.time(); a = all_aucs(lab); k = max(a, key=a.get)
            prog["null_max"].append(a[k]); prog["null_argmax"].append(k); json.dump(prog, open(fn_p, "w"))
            h = sum(v >= prog["obs_max"] for v in prog["null_max"])
            log(f"perm {len(prog['null_max'])}: max {a[k]:.3f} ({k}); {time.time()-t1:.0f}s; exceedances {h}")
        MODE = "combine"

if MODE == "combine":
    prog = json.load(open(os.path.join(OUT, "classifier_maxperm_progress.json")))
    nm = np.array(prog["null_max"]); k = len(nm); h = int((nm >= prog["obs_max"]).sum())
    p = h / k if h >= 10 else (1 + h) / (1 + k)
    obs = pd.Series(prog["observed"]).sort_values(ascending=False)
    out = {"observed_max_auc_1rep": prog["obs_max"], "observed_argmax": prog["obs_argmax"], "n_perm": k, "n_null_max_ge_obs": h,
           "familywise_p": p, "stopping": "Besag-Clifford h=10" if h >= 10 else "fixed n / time budget",
           "null_max_mean": nm.mean() if k else np.nan, "null_max_q95": np.quantile(nm, 0.95) if k else np.nan,
           "second_best_obs": obs.index[1] + f" {obs.iloc[1]:.3f}", "observed_top5": "; ".join(f"{i} {v:.3f}" for i, v in obs.head(5).items())}
    pd.DataFrame([out]).round(4).to_csv(os.path.join(OUT, "classifier_maxperm.csv"), index=False)
    obs.rename("patient_auc_1rep").to_csv(os.path.join(OUT, "classifier_observed_1rep_36.csv"))
    log("MAXPERM\n" + json.dumps(out, indent=1, default=float))
log("done")
