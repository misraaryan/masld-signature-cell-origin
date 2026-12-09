"""
16_external_bulk_null.py - revision: Null 2 built from a REAL external bulk cohort.

GSE135251 (Govaere et al. 2020, bulk liver RNA-seq, 216 biopsies: 206 NAFLD + 10 controls, fibrosis stage F0-4 for all;
HTSeq gene counts per sample, Ensembl IDs). No sex or batch is given in the GEO metadata, so the design is ~ F
(numeric stage). Genes kept with >= 10 counts in >= 10% of samples; PyDESeq2 defaults (BH, Cook's, independent
filtering). Ensembl IDs are mapped to the snRNA gene symbols with the HGNC complete set (approved symbol; if it is
not among the snRNA symbols, a previous or alias symbol that is); duplicates keep the smallest padj.
Fibrosis pools: padj < 0.05 (all directions) and padj < 0.05 with log2FC > 0 (up-only). NOTE: the Govaere 2020
signature was derived from this very cohort, so each signature's own genes are excluded from the pool before drawing.
Null 2 (as in 12): 10,000 random sets of the signature's size from the pool, matched gene-for-gene on snRNA overall
mean log-normalised expression decile (deciles defined within the pool); statistics: argmax chol+stellate share
(07) and abundance-weighted chol+stellate share (11); GSE202379 and GSE244832. Fold and one-sided p (+1).
Outputs: results/revision/gse135251_deseq2_F.csv, external_bulk_null.csv, external_pool_composition.csv
Usage: python -I 16_external_bulk_null.py <results_dir>
"""
import sys, os, gzip, glob, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from revision_common import TYPES, ALLT, CS, SEED, NNULL, SIGORDER, REP_PROC, map_signatures, load_cache

warnings.filterwarnings("ignore")
RES = sys.argv[1]; OUT = os.path.join(RES, "revision")
BULK = os.environ.get("GSE135251_DIR", "data/GSE135251")
HGNC = os.environ.get("HGNC_FILE", "data/annotation/hgnc_complete_set.txt")
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
pd.set_option("display.width", 250)
iH, iC, iS = ALLT.index("Hepatocyte"), ALLT.index("Cholangiocyte"), ALLT.index("Stellate/Fibroblast")

# ---- metadata ------------------------------------------------------------------------------------------------
rows = {}
with gzip.open(os.path.join(BULK, "GSE135251_series_matrix.txt.gz"), "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"): rows["gsm"] = [x.strip('"\n') for x in line.split("\t")[1:]]
        if line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"\n') for x in line.split("\t")[1:]]; key = vals[0].split(":")[0]
            rows[key] = [v.split(": ", 1)[1] if ": " in v else v for v in vals]
meta = pd.DataFrame(rows).set_index("gsm"); meta["F"] = meta["fibrosis stage"].astype(float)
log(f"metadata: {len(meta)} samples; F {meta.F.value_counts().sort_index().to_dict()}; groups {meta['group in paper'].value_counts().to_dict()}")

# ---- counts --------------------------------------------------------------------------------------------------
fn_de = os.path.join(OUT, "gse135251_deseq2_F.csv")
if not os.path.exists(fn_de):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    cols = {}
    for fn in sorted(glob.glob(os.path.join(BULK, "raw", "*.counts.txt.gz"))):
        gsm = os.path.basename(fn).split("_")[0]
        s = pd.read_csv(fn, sep="\t", header=None, index_col=0)[1]
        cols[gsm] = s[~s.index.str.startswith("__")].astype(np.int32)
    counts = pd.DataFrame(cols).T.loc[meta.index]
    log(f"counts {counts.shape}")
    keep = (counts >= 10).sum(0) >= np.ceil(0.10 * len(counts)); counts = counts.loc[:, keep]
    log(f"genes kept (>=10 counts in >=10% of samples): {counts.shape[1]}")
    m = meta[["F"]].copy()
    dds = DeseqDataSet(counts=counts, metadata=m, design="~F", size_factors_fit_type="poscounts", refit_cooks=True, n_cpus=6, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=np.asarray(dds.obsm["design_matrix"].columns == "F", dtype=float), n_cpus=6, quiet=True)
    ds.summary(); ds.results_df.sort_values("pvalue").to_csv(fn_de); del dds, ds, counts
DE = pd.read_csv(fn_de, index_col=0)
log(f"DESeq2 ~F: {len(DE)} genes; padj<0.05 {int((DE.padj < 0.05).sum())} (up {int(((DE.padj < 0.05) & (DE.log2FoldChange > 0)).sum())})")

# ---- Ensembl -> snRNA symbol -----------------------------------------------------------------------------------
H = pd.read_csv(HGNC, sep="\t", usecols=["symbol", "alias_symbol", "prev_symbol", "ensembl_gene_id"], dtype=str).dropna(subset=["ensembl_gene_id"])
d1 = load_cache(RES, "GSE202379"); SN = set(d1["genes"])
def to_sym(r):
    if r.symbol in SN: return r.symbol
    for col in ("prev_symbol", "alias_symbol"):
        if isinstance(r[col], str):
            for a in r[col].split("|"):
                if a in SN: return a
    return r.symbol
H["snsym"] = H.apply(to_sym, axis=1); e2s = dict(zip(H.ensembl_gene_id, H.snsym))
DE["symbol"] = DE.index.map(lambda e: e2s.get(e.split(".")[0]))
DS = DE.dropna(subset=["symbol", "padj"]).sort_values("padj").drop_duplicates("symbol").set_index("symbol")
log(f"mapped to symbols: {len(DS)} genes with padj; in snRNA (GSE202379): {len(DS.index.intersection(list(SN)))}")
pools = {"padj<0.05": DS.index[DS.padj < 0.05], "padj<0.05, up with F": DS.index[(DS.padj < 0.05) & (DS.log2FoldChange > 0)]}
for k, v in pools.items(): log(f"pool {k}: {len(v)} genes")

# ---- per-cohort gene statistics (as in 12) -----------------------------------------------------------------------
def weighted_share(C):
    tot = C.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, C / tot, np.nan)
    F = np.nanmean(f, 0); return F[iC] + F[iS], F[iH]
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

res, comp = [], []
for cohort in ("GSE202379", "GSE244832"):
    GS = cohort_stats(cohort); sig_genes, _ = map_signatures(GS.index); rng = np.random.default_rng(SEED)
    for pname, pool in pools.items():
        P0 = GS.loc[GS.index.intersection(pool)].dropna(subset=["overall"])
        comp.append({"cohort": cohort, "pool": pname, "n_genes": len(P0), "argmax_chol_stellate": P0.top.isin(CS).mean(),
                     "argmax_hepatocyte": (P0.top == "Hepatocyte").mean(), "weighted_chol_stellate": np.nanmean(P0.w_cs),
                     "weighted_hepatocyte": np.nanmean(P0.w_hep)})
        for s in SIGORDER:
            gl = sig_genes[s]; S = GS.loc[gl]; P = P0.drop(index=[g for g in gl if g in P0.index])
            edges = np.quantile(P.overall.values, np.linspace(0.1, 0.9, 9))
            pdec = np.searchsorted(edges, P.overall.values); by = {k: np.where(pdec == k)[0] for k in range(10)}
            sdec = np.searchsorted(edges, S.overall.values); cnt = {k: int((sdec == k).sum()) for k in range(10) if (sdec == k).any()}
            idx = np.stack([np.concatenate([rng.choice(by[k], c, replace=len(by[k]) < c) for k, c in cnt.items()]) for _ in range(NNULL)])
            na, nw = P.top.isin(CS).values.astype(float)[idx].mean(1), np.nanmean(P.w_cs.values[idx], 1)
            oa, ow = S.top.isin(CS).mean(), np.nanmean(S.w_cs)
            res.append({"cohort": cohort, "pool": pname, "pool_size_after_excluding_signature": len(P), "signature": s, "n_genes": len(gl),
                        "n_signature_genes_in_pool": int(sum(g in P0.index for g in gl)),
                        "n_signature_genes_padj05_up": int(sum(g in pools["padj<0.05, up with F"] for g in gl)),
                        "obs_argmax_chol_stellate": oa, "null_argmax_mean": na.mean(), "fold_argmax": oa / na.mean(),
                        "p_argmax": (1 + (na >= oa).sum()) / (1 + NNULL),
                        "obs_weighted_chol_stellate": ow, "null_weighted_mean": nw.mean(), "fold_weighted": ow / nw.mean(),
                        "p_weighted": (1 + (nw >= ow).sum()) / (1 + NNULL)})
    log(f"{cohort} done")
R = pd.DataFrame(res); R.round(5).to_csv(os.path.join(OUT, "external_bulk_null.csv"), index=False)
CP = pd.DataFrame(comp); CP.round(4).to_csv(os.path.join(OUT, "external_pool_composition.csv"), index=False)
log("POOL COMPOSITION\n" + CP.round(3).to_string())
log("EXTERNAL NULL 2\n" + R.round(4).to_string())
# signature genes in the external DE
for s in SIGORDER:
    gl = map_signatures(pd.Index(list(SN)))[0][s]; d = DS.reindex(gl)
    log(f"{s}: in GSE135251 DE {int(d.padj.notna().sum())}/{len(gl)}; padj<0.05 {int((d.padj < 0.05).sum())} "
        f"(up {int(((d.padj < 0.05) & (d.log2FoldChange > 0)).sum())}, down {int(((d.padj < 0.05) & (d.log2FoldChange < 0)).sum())})")
log("done")
