"""
12_fibrosis_null.py - revision step 2: a fibrosis-aware null ("is the chol+stellate enrichment specific to the
signatures, or just what any fibrosis-associated gene looks like?").

(a) Bulk-like pseudobulk: raw counts of ALL nuclei summed per patient (38 staged GSE202379 patients; cache from 11).
    PyDESeq2 ~ gender + F (F0-4 numeric), genes with >= 10 counts in >= 3 patients, BH (DESeq2 defaults).
    Fibrosis pool = genes with padj < 0.05 (if < 300, the top 1,000 by p-value; reported).
(b) Null 2: 10,000 random gene sets of the signature's size drawn from the pool, matched gene-for-gene on overall
    mean log-normalised expression decile (deciles defined within the pool; signature genes are binned with the
    pool's decile edges). Statistics: (i) chol+stellate share by argmax (top type of mean log-normalised expression,
    as in 07); (ii) the abundance-weighted chol+stellate share of bulk signal (11). Fold = observed / null mean;
    one-sided p (+1). GSE244832: same pool (genes present), its own argmax and weighted shares.
(c) Pool composition vs genome; signature-pool overlap.
(d) Direction: per signature, the sign of the bulk-like log2FC per F unit, n padj<0.05, and the number of
    hepatocyte-specific genes (argmax hepatocyte; and hepatocyte weighted share > 50%).
Outputs (results/revision/): bulklike_deseq2_F.csv, fibrosis_null.csv, fibrosis_pool_composition.csv,
signature_direction_bulklike.csv
Usage: python -I 12_fibrosis_null.py <results_dir>
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from revision_common import (TYPES, ALLT, CS, SEED, NNULL, SIGORDER, REP_PROC, slug, map_signatures, load_cache, SIGS)

warnings.filterwarnings("ignore")
RES = sys.argv[1]; OUT = os.path.join(RES, "revision")
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
iH, iC, iS = ALLT.index("Hepatocyte"), ALLT.index("Cholangiocyte"), ALLT.index("Stellate/Fibroblast")
pd.set_option("display.width", 250)


def weighted_share(C):
    tot = C.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, C / tot, np.nan)
    F = np.nanmean(f, 0)
    return F[iC] + F[iS], F[iH]


# ---- (a) bulk-like DESeq2 --------------------------------------------------------------------------------------
d = load_cache(RES, "GSE202379"); genes = pd.Index(d["genes"]); meta = d["meta"]
st = meta.group.isin(["F0-2", "F3-4"]).values
fn_de = os.path.join(OUT, "bulklike_deseq2_F.csv")
if not os.path.exists(fn_de):
    counts = pd.DataFrame(np.round(d["C"][st].sum(1)).astype(np.int64), index=meta.index[st], columns=genes)
    m = meta.loc[st, ["gender", "F_stage"]].copy(); m["F"] = m.F_stage.astype(float); m["gender"] = m.gender.astype(str)
    keep = (counts >= 10).sum(0) >= 3; counts = counts.loc[:, keep]
    log(f"bulk-like DESeq2: {counts.shape[0]} patients x {counts.shape[1]} genes; F distribution {m.F.value_counts().sort_index().to_dict()}")
    dds = DeseqDataSet(counts=counts, metadata=m, design="~gender + F", size_factors_fit_type="poscounts",
                       refit_cooks=True, n_cpus=4, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=np.asarray(dds.obsm["design_matrix"].columns == "F", dtype=float), n_cpus=4, quiet=True)
    ds.summary(); DE = ds.results_df.sort_values("pvalue"); DE.to_csv(fn_de)
DE = pd.read_csv(fn_de, index_col=0)
n05 = int((DE.padj < 0.05).sum())
if n05 >= 300:
    pool = DE.index[DE.padj < 0.05]; pool_rule = f"padj<0.05 ({n05} genes)"
else:
    pool = DE.dropna(subset=["pvalue"]).sort_values("pvalue").index[:1000]; pool_rule = f"top 1,000 by p (only {n05} genes at padj<0.05)"
log(f"bulk-like DE: {len(DE)} genes tested; padj<0.05: {n05} (up {int(((DE.padj < 0.05) & (DE.log2FoldChange > 0)).sum())}, "
    f"down {int(((DE.padj < 0.05) & (DE.log2FoldChange < 0)).sum())}); padj<0.10: {int((DE.padj < 0.1).sum())}; pool rule: {pool_rule}")

# ---- per-cohort gene statistics -------------------------------------------------------------------------------
def cohort_stats(cohort):
    dd = load_cache(RES, cohort); g = pd.Index(dd["genes"])
    fcs, fh = np.concatenate([np.stack(weighted_share(dd["C"][:, :, i:i + 4000])) for i in range(0, dd["C"].shape[2], 4000)], 1)
    if cohort == "GSE202379":
        A = pd.read_csv(os.path.join(RES, "signature_localisation", "all_genes_mean_expr_by_celltype.csv.gz"), index_col=0)
        top, overall = A["top_type"].reindex(g), A["overall_mean"].reindex(g)
    else:
        a = ad.read_h5ad(os.path.join(REP_PROC, "gse244832_atlas.h5ad")); X = a.X.tocsr(); ct = a.obs.cell_type_broad.astype(str).values
        assert (a.var_names == g).all(); del a
        tix = np.array([TYPES.index(c) if c in TYPES else -1 for c in ct]); ok = tix >= 0
        G = sp.csr_matrix((np.ones(ok.sum(), np.float32), (tix[ok], np.where(ok)[0])), shape=(len(TYPES), len(ct)))
        sums = np.asarray((G @ X).todense()) / np.bincount(tix[ok], minlength=len(TYPES))[:, None]
        top = pd.Series(np.array(TYPES)[sums.argmax(0)], index=g); overall = pd.Series(np.asarray(X.mean(0)).ravel(), index=g); del X
    return pd.DataFrame({"top": top, "overall": overall, "w_cs": fcs, "w_hep": fh}, index=g)

rows, comp_rows, dir_rows = [], [], []
for cohort in ("GSE202379", "GSE244832"):
    GS = cohort_stats(cohort); sig_genes, _ = map_signatures(GS.index)
    P = GS.loc[GS.index.intersection(pool)].dropna(subset=["overall"])
    edges = np.quantile(P.overall.values, np.linspace(0.1, 0.9, 9))
    P_dec = np.searchsorted(edges, P.overall.values); by_dec = {k: np.where(P_dec == k)[0] for k in range(10)}
    P_cs_arg = P.top.isin(CS).values.astype(float); P_w = P.w_cs.values
    comp = {"cohort": cohort, "set": f"fibrosis pool ({pool_rule}; {len(P)} genes present)",
            "argmax_chol_stellate": P_cs_arg.mean(), "argmax_hepatocyte": (P.top == "Hepatocyte").mean(),
            "weighted_chol_stellate": np.nanmean(P_w), "weighted_hepatocyte": np.nanmean(P.w_hep)}
    comp_rows.append(comp)
    comp_rows.append({"cohort": cohort, "set": f"all genes ({len(GS)})", "argmax_chol_stellate": GS.top.isin(CS).mean(),
                      "argmax_hepatocyte": (GS.top == "Hepatocyte").mean(), "weighted_chol_stellate": np.nanmean(GS.w_cs),
                      "weighted_hepatocyte": np.nanmean(GS.w_hep)})
    for sub in ("up", "down"):
        ix = P.index.intersection(DE.index[DE.log2FoldChange > 0] if sub == "up" else DE.index[DE.log2FoldChange < 0])
        comp_rows.append({"cohort": cohort, "set": f"fibrosis pool, {sub} with F ({len(ix)})",
                          "argmax_chol_stellate": P.loc[ix].top.isin(CS).mean(), "argmax_hepatocyte": (P.loc[ix].top == "Hepatocyte").mean(),
                          "weighted_chol_stellate": np.nanmean(P.loc[ix].w_cs), "weighted_hepatocyte": np.nanmean(P.loc[ix].w_hep)})
    rng = np.random.default_rng(SEED)
    pools = {"pool (all directions)": P, "pool (up with F only)": P.loc[P.index.intersection(DE.index[DE.log2FoldChange > 0])]}
    for s in SIGORDER:
      gl = sig_genes[s]; S = GS.loc[gl]
      for pname, PP in pools.items():
        edges = np.quantile(PP.overall.values, np.linspace(0.1, 0.9, 9))
        P_dec = np.searchsorted(edges, PP.overall.values); by_dec = {k: np.where(P_dec == k)[0] for k in range(10)}
        P_cs_arg = PP.top.isin(CS).values.astype(float); P_w = PP.w_cs.values
        sdec = np.searchsorted(edges, S.overall.values)
        cnt = {k: int((sdec == k).sum()) for k in range(10) if (sdec == k).any()}
        repl = any(len(by_dec[k]) < c for k, c in cnt.items())
        idx = np.stack([np.concatenate([rng.choice(by_dec[k], c, replace=len(by_dec[k]) < c) for k, c in cnt.items()]) for _ in range(NNULL)])
        n_arg, n_w = P_cs_arg[idx].mean(1), np.nanmean(P_w[idx], 1)
        o_arg, o_w = S.top.isin(CS).mean(), np.nanmean(S.w_cs)
        inpool = [g for g in gl if g in PP.index]
        rows.append({"cohort": cohort, "signature": s, "null_pool": f"{pname}, {len(PP)} genes", "n_genes": len(gl), "n_in_pool": len(inpool), "pool": pool_rule,
                     "obs_argmax_chol_stellate": o_arg, "null2_argmax_mean": n_arg.mean(), "fold_argmax": o_arg / n_arg.mean(),
                     "p_argmax": (1 + (n_arg >= o_arg).sum()) / (1 + NNULL),
                     "obs_weighted_chol_stellate": o_w, "null2_weighted_mean": n_w.mean(), "fold_weighted": o_w / n_w.mean(),
                     "p_weighted": (1 + (n_w >= o_w).sum()) / (1 + NNULL), "sampled_with_replacement": repl})
      if True:  # per-signature direction summary (discovery only)
        if cohort == "GSE202379":
            de = DE.reindex(gl)
            sgn = pd.Series({g: (-1 if g in SIGS[s]["down"] else 1) for g in gl})
            agree = np.sign(de.log2FoldChange) == sgn
            dir_rows.append({"signature": s, "n_genes": len(gl), "n_tested": int(de.log2FoldChange.notna().sum()),
                             "n_up_with_F": int((de.log2FoldChange > 0).sum()), "n_down_with_F": int((de.log2FoldChange < 0).sum()),
                             "frac_up_with_F": (de.log2FoldChange > 0).sum() / de.log2FoldChange.notna().sum(),
                             "n_direction_matches_published": int(agree.sum()),
                             "n_padj05": int((de.padj < 0.05).sum()), "n_padj05_up": int(((de.padj < 0.05) & (de.log2FoldChange > 0)).sum()),
                             "n_padj05_down": int(((de.padj < 0.05) & (de.log2FoldChange < 0)).sum()),
                             "median_log2FC_per_F": de.log2FoldChange.median(),
                             "n_argmax_hepatocyte": int((S.top == "Hepatocyte").sum()),
                             "n_weighted_hepatocyte_gt50": int((S.w_hep > 0.5).sum()),
                             "hepatocyte_genes": ";".join(S.index[S.top == "Hepatocyte"]),
                             "down_with_F_genes": ";".join(de.index[de.log2FoldChange < 0])})
    log(f"{cohort}: pool genes present {len(P)}")

R = pd.DataFrame(rows); R.round(5).to_csv(os.path.join(OUT, "fibrosis_null.csv"), index=False)
CP = pd.DataFrame(comp_rows); CP.round(4).to_csv(os.path.join(OUT, "fibrosis_pool_composition.csv"), index=False)
DR = pd.DataFrame(dir_rows); DR.round(4).to_csv(os.path.join(OUT, "signature_direction_bulklike.csv"), index=False)
log("FIBROSIS NULL\n" + R.drop(columns="pool").round(3).to_string())
log("POOL COMPOSITION\n" + CP.round(3).to_string())
log("DIRECTION\n" + DR.drop(columns=["hepatocyte_genes", "down_with_F_genes"]).round(3).to_string())
for _, r in DR.iterrows(): log(f"  {r.signature}: hepatocyte genes {r.hepatocyte_genes}; down with F: {r.down_with_F_genes}")
log("done")
