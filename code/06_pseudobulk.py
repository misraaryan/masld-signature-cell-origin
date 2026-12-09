"""
06_pseudobulk.py - primary analysis: patient-level pseudobulk per broad cell type (GSE202379).
(0) Pseudobulk: raw counts summed per patient x broad cell type (a patient's samples are pooled);
    a patient/cell-type pair is kept only with >= 20 nuclei. Two sets, saved separately:
    'staged' = 38 staged MASLD biopsy patients; 'all' = + healthy controls and end-stage explants.
(a) DE per cell type with pyDESeq2 (staged set): design ~ gender + group (advanced F3-4 vs mild F0-2),
    and a trend model ~ gender + F (F0-F4 numeric). Genes kept if >= 10 counts in >= 3 patients.
    BH-FDR (DESeq2 independent filtering + Cook's filtering, defaults).
(b) Govaere 2020 25-gene fibrosis signature: (i) mean log-normalised expression of each signature gene by
    cell type across all nuclei (heatmap); (ii) per cell type, signed mean z-score of the signature on
    pseudobulk log-CPM (z across patients within the cell type), Spearman rho with F stage, BH across
    cell types; group means incl. healthy and end-stage.
(c) Sanity check classifier: logistic regression (L2, balanced) with leave-one-patient-out on each cell
    type's pseudobulk log-CPM; top 500 most variable genes and scaling chosen in the training fold only;
    patient-level AUC with 1,000-resample bootstrap CI.
Usage: python -I 06_pseudobulk.py <results_dir>
"""
import sys, os, time, json, threading, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, psutil
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
OUT = os.path.join(RES, "pseudobulk"); os.makedirs(OUT, exist_ok=True)
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
MIN_N, SEED = 20, 0
UP = ["AKR1B10", "ANKRD29", "CCL20", "CFAP221", "CLIC6", "COL1A1", "COL1A2", "DTNA", "DUSP8", "EPB41L4A",
      "FERMT1", "GDF15", "HECW1", "IL32", "ITGBL1", "LTBP2", "PDGFA", "PPAPDC1A", "RGS4", "SCTR", "STMN2",
      "THY1", "TNFRSF12A", "TYMS"]
DOWN = ["HSD17B14"]
ALIAS = {"PPAPDC1A": "PLPP4"}

proc = psutil.Process(); PEAK = [0]; T0 = time.time()
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_watch, daemon=True).start()
def log(m): print(f"[{time.time()-T0:6.0f}s] [mem {proc.memory_info().rss/1e9:.2f}/peak {PEAK[0]/1e9:.2f} GB] {m}", flush=True)
def slug(t): return t.replace("/", "_")

# ---- (0) pseudobulk --------------------------------------------------------------------------------
obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[
    ["patient_id", "disease_status", "F_stage", "gender", "cell_type_broad"]].copy()
q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"))
assert (q.obs_names == obs.index).all()
genes = q.var_names.copy()
X = q.X.tocsr(); del q
log(f"counts loaded {X.shape}")

key = obs["patient_id"].astype(str) + "|" + obs["cell_type_broad"].astype(str)
codes, uniq = pd.factorize(key)
G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
PB = pd.DataFrame(np.asarray((G @ X).todense()).round().astype(np.int64), index=uniq, columns=genes)
ncount = pd.Series(np.bincount(codes), index=uniq)
log(f"pseudobulk {PB.shape}")

# signature gene expression by cell type across all nuclei (b-i), computed while X is in memory
sig_genes = [ALIAS.get(g, g) if ALIAS.get(g, g) in genes else g for g in UP + DOWN]
present = [g for g in sig_genes if g in genes]
missing = [g for g in sig_genes if g not in genes]
log(f"signature genes present {len(present)}/{len(sig_genes)}; missing {missing}")
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
gi = [genes.get_loc(g) for g in present]
Xs = X[:, gi].toarray() / lib[:, None] * 1e4
Xs = np.log1p(Xs)
ct = obs["cell_type_broad"].astype(str).values
ct_keep = [t for t in TYPES + ["Cycling"] if (ct == t).sum() > 0]
mean_expr = pd.DataFrame({t: Xs[ct == t].mean(0) for t in ct_keep}, index=present)
frac_expr = pd.DataFrame({t: (Xs[ct == t] > 0).mean(0) for t in ct_keep}, index=present)
del X, Xs, G

pmeta = obs.groupby("patient_id", observed=True)[["disease_status", "F_stage", "gender"]].first()
pmeta.index = pmeta.index.astype(str)
def pb_set(t, staged_only):
    rows = [k for k in PB.index if k.endswith("|" + t) and ncount[k] >= MIN_N]
    pats = [k.split("|")[0] for k in rows]
    m = pmeta.loc[pats].copy(); m["n_nuclei"] = ncount[rows].values
    if staged_only:
        keep = ~m["disease_status"].isin(["Healthy control", "end stage"])
        rows = [r for r, k in zip(rows, keep) if k]; m = m[keep.values]
    c = PB.loc[rows].copy(); c.index = m.index
    return c, m

summary = []
for t in TYPES:
    for setname, so in (("staged", True), ("all", False)):
        c, m = pb_set(t, so)
        c.to_csv(os.path.join(OUT, f"pb_counts_{setname}_{slug(t)}.csv.gz"))
        m.to_csv(os.path.join(OUT, f"pb_meta_{setname}_{slug(t)}.csv"))
    c, m = pb_set(t, True)
    summary.append({"cell_type": t, "patients_staged": len(m), "mild": int((m.F_stage <= 2).sum()),
                    "advanced": int((m.F_stage >= 3).sum()), "median_nuclei": float(m.n_nuclei.median()) if len(m) else 0})
summ = pd.DataFrame(summary).set_index("cell_type")
summ.to_csv(os.path.join(OUT, "pseudobulk_eligibility.csv")); log("eligibility\n" + summ.to_string())
DTYPES = [t for t in TYPES if summ.loc[t, "mild"] >= 5 and summ.loc[t, "advanced"] >= 5]
log(f"cell types analysed: {DTYPES}")

# ---- (a) DESeq2 ------------------------------------------------------------------------------------
def run_deseq(c, m, design, contrast_fn):
    keep = (c >= 10).sum(0) >= 3
    c = c.loc[:, keep]
    dds = DeseqDataSet(counts=c, metadata=m, design=design, size_factors_fit_type="poscounts",
                       refit_cooks=True, n_cpus=4, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=contrast_fn(dds), n_cpus=4, quiet=True)
    ds.summary()
    return ds.results_df.sort_values("pvalue"), int(keep.sum())

de_rows = []
for t in DTYPES:
    c, m = pb_set(t, True)
    m = m.copy(); m["group"] = np.where(m.F_stage >= 3, "advanced", "mild"); m["F"] = m.F_stage.astype(float)
    m["gender"] = m["gender"].astype(str)
    for name, design, cf in (
            ("adv_vs_mild", "~gender + group", lambda d: ["group", "advanced", "mild"]),
            ("trend_F", "~gender + F", lambda d: np.asarray(d.obsm["design_matrix"].columns == "F", dtype=float))):
        t1 = time.time()
        try:
            r, ng = run_deseq(c, m, design, cf)
        except Exception as e:
            log(f"DESeq2 failed for {t}/{name}: {e}"); continue
        r.to_csv(os.path.join(OUT, f"de_{name}_{slug(t)}.csv"))
        sig5, sig10 = r[r.padj < 0.05], r[r.padj < 0.10]
        top = r.dropna(subset=["padj"]).head(10)
        de_rows.append({"cell_type": t, "test": name, "patients": len(m), "genes_tested": ng,
                        "DEG_FDR05": len(sig5), "DEG_FDR05_up": int((sig5.log2FoldChange > 0).sum()),
                        "DEG_FDR05_down": int((sig5.log2FoldChange < 0).sum()), "DEG_FDR10": len(sig10),
                        "min_padj": float(r.padj.min()),
                        "top_genes": "; ".join(f"{g}({row.log2FoldChange:+.2f},q={row.padj:.2g})" for g, row in top.iterrows()),
                        "seconds": round(time.time() - t1)})
        log(f"DE {t} {name}: FDR<0.05 {len(sig5)}, FDR<0.1 {len(sig10)}, min q {r.padj.min():.3g}")
DE = pd.DataFrame(de_rows); DE.to_csv(os.path.join(RES, "pseudobulk_de_summary.csv"), index=False)

if len(DE):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, test, title in zip(axes, ["adv_vs_mild", "trend_F"], ["F3-4 vs F0-2", "Trend over F0-F4"]):
        d = DE[DE.test == test].set_index("cell_type").reindex(DTYPES)
        x = np.arange(len(DTYPES))
        ax.bar(x - 0.2, d.DEG_FDR05.fillna(0), 0.4, label="FDR < 0.05", color="#c44e52")
        ax.bar(x + 0.2, d.DEG_FDR10.fillna(0), 0.4, label="FDR < 0.10", color="#dd8452", alpha=0.7)
        for i, v in enumerate(d.DEG_FDR05.fillna(0)): ax.text(i - 0.2, v, int(v), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(DTYPES, rotation=35, ha="right", fontsize=8); ax.set_title(title, fontsize=9)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Number of DEGs (pyDESeq2)"); axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_pseudobulk_deg_counts.png"), dpi=300); plt.close(fig)

# ---- (b) Govaere signature --------------------------------------------------------------------------
mean_expr.to_csv(os.path.join(RES, "signature_gene_mean_expr_by_celltype.csv"))
frac_expr.to_csv(os.path.join(RES, "signature_gene_frac_expr_by_celltype.csv"))
top_ct = mean_expr.idxmax(axis=1).rename("highest_cell_type")
z = mean_expr.sub(mean_expr.mean(1), axis=0).div(mean_expr.std(1).replace(0, np.nan), axis=0)
fig, ax = plt.subplots(figsize=(6.2, 7.2))
im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
ax.set_xticks(range(z.shape[1])); ax.set_xticklabels(z.columns, rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(z.shape[0])); ax.set_yticklabels([g + (" (down)" if g in DOWN else "") for g in z.index], fontsize=7)
plt.colorbar(im, ax=ax, label="Row z-score of mean log-normalised expression", shrink=0.6)
ax.set_title("Govaere 2020 fibrosis signature: expression by cell type", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_signature_genes_by_celltype.png"), dpi=300); plt.close(fig)
log("highest cell type per signature gene: " + top_ct.value_counts().to_dict().__repr__())

def logcpm(c):
    return np.log2(c.div(c.sum(1), axis=0) * 1e6 + 1)

sig_rows, grp_rows, gene_rows = [], [], []
order = ["Healthy", "F0-1", "F2", "F3", "F4", "End-stage"]
def grp(r):
    if r.disease_status == "Healthy control": return "Healthy"
    if r.disease_status == "end stage": return "End-stage"
    return "F0-1" if r.F_stage <= 1 else f"F{int(r.F_stage)}"
for t in DTYPES:
    for setname in ("staged", "all"):
        c, m = pb_set(t, setname == "staged")
        L = logcpm(c)
        gs = [g for g in present if g in L.columns and L[g].std() > 0]
        Z = (L[gs] - L[gs].mean()) / L[gs].std()
        sign = pd.Series([-1.0 if g in DOWN else 1.0 for g in gs], index=gs)
        score = (Z * sign).mean(1)
        if setname == "staged":
            for gname in gs:  # per-gene contribution: which genes drive each cell type's score
                gr, gp = spearmanr(m.F_stage, L[gname])
                gene_rows.append({"cell_type": t, "gene": gname, "direction": "down" if gname in DOWN else "up",
                                  "rho_vs_F": gr, "p": gp, "mean_logCPM": L[gname].mean()})
            rho, p = spearmanr(m.F_stage, score)
            sig_rows.append({"cell_type": t, "patients": len(m), "genes_used": len(gs), "spearman_rho": rho, "p": p,
                             "mean_score_mild": score[m.F_stage <= 2].mean(), "mean_score_adv": score[m.F_stage >= 3].mean()})
        else:
            g_ = m.apply(grp, axis=1)
            for k in order:
                if (g_ == k).any():
                    grp_rows.append({"cell_type": t, "group": k, "n": int((g_ == k).sum()), "mean_score": score[g_ == k].mean()})
GR = pd.DataFrame(gene_rows); GR["q_BH_within_celltype"] = GR.groupby("cell_type")["p"].transform(lambda x: multipletests(x, method="fdr_bh")[1])
GR.round(4).to_csv(os.path.join(RES, "signature_gene_rho_by_celltype.csv"), index=False)
S = pd.DataFrame(sig_rows); S["q_BH"] = multipletests(S.p, method="fdr_bh")[1]
S = S.round(4); S.to_csv(os.path.join(RES, "signature_score_vs_F_by_celltype.csv"), index=False)
pd.DataFrame(grp_rows).round(4).to_csv(os.path.join(RES, "signature_score_by_group_all_patients.csv"), index=False)
log("signature rho:\n" + S.to_string())
fig, ax = plt.subplots(figsize=(5.2, 3.2))
Ss = S.set_index("cell_type").reindex(DTYPES)
cols = ["#c44e52" if q < 0.05 else "#dd8452" if p < 0.05 else "#999999" for p, q in zip(Ss.p, Ss.q_BH)]
ax.barh(range(len(Ss)), Ss.spearman_rho, color=cols)
for i, (r, p, q) in enumerate(zip(Ss.spearman_rho, Ss.p, Ss.q_BH)):
    ax.text(r + (0.01 if r >= 0 else -0.01), i, f"p={p:.2g}, q={q:.2g}", va="center", ha="left" if r >= 0 else "right", fontsize=7)
ax.set_yticks(range(len(Ss))); ax.set_yticklabels(Ss.index, fontsize=8); ax.axvline(0, color="black", lw=0.6)
ax.set_xlabel("Spearman rho: signature score vs F stage (pseudobulk)"); ax.set_xlim(-0.8, 0.8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_signature_rho_by_celltype.png"), dpi=300); plt.close(fig)

# ---- (c) LOPO logistic regression on pseudobulk -----------------------------------------------------
rng = np.random.default_rng(SEED); cls_rows, cls_pred = [], []
for t in DTYPES:
    c, m = pb_set(t, True)
    L = logcpm(c); L = L.loc[:, (c >= 10).sum(0) >= 3]
    y = (m.F_stage >= 3).astype(int).values; p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False
        v = L.values[tr].var(0); idx = np.argsort(v)[::-1][:500]
        sc_ = StandardScaler().fit(L.values[tr][:, idx])
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(sc_.transform(L.values[tr][:, idx]), y[tr])
        p[i] = clf.predict_proba(sc_.transform(L.values[[i]][:, idx]))[0, 1]
    auc = roc_auc_score(y, p); boots = []
    for _ in range(1000):
        b = rng.integers(0, len(y), len(y))
        if y[b].min() != y[b].max(): boots.append(roc_auc_score(y[b], p[b]))
    cls_rows.append({"cell_type": t, "patients": len(y), "auc_LOPO": auc,
                     "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
    cls_pred += [{"cell_type": t, "patient_id": pid, "label": int(yy), "prob": float(pp)} for pid, yy, pp in zip(m.index, y, p)]
    log(f"pseudobulk LOPO {t}: AUC {auc:.3f} [{np.percentile(boots, 2.5):.2f}, {np.percentile(boots, 97.5):.2f}]")
pd.DataFrame(cls_rows).round(4).to_csv(os.path.join(RES, "pseudobulk_lopo_logreg.csv"), index=False)
pd.DataFrame(cls_pred).to_csv(os.path.join(OUT, "pseudobulk_lopo_predictions.csv"), index=False)
log(f"done; total {time.time()-T0:.0f}s; peak RSS {PEAK[0]/1e9:.2f} GB")
