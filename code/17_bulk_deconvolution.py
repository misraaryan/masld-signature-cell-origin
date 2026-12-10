"""
17_bulk_deconvolution.py - estimate cell-type RNA fractions in GSE135251 bulk biopsies (n=216) with NNLS against a
GSE202379 single-nucleus reference built WITHOUT any signature gene (leave-signature-out), then ask how much of each
signature's association with fibrosis stage is carried by cholangiocyte + stellate-cell abundance.
Usage: SUPP=<supp_signature_gene_attribution.csv> python -I 17_bulk_deconvolution.py <results_dir> <gse135251_dir> <hgnc_file> <out_dir>
Options (environment): NMARK markers per type (default 50), WEIGHT=0 for unweighted NNLS (sensitivity runs used 25/50/100 and WEIGHT 0/1).
"""
import sys, os, gzip, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr, rankdata
from revision_common import TYPES, ALLT, SIGS, SIGORDER, map_signatures, load_cache
RES, BULK, HGNC, OUT = sys.argv[1:5]; WEIGHT = os.environ.get("WEIGHT","1")=="1"; os.makedirs(OUT, exist_ok=True)
NMARK = int(os.environ.get("NMARK", 50))

# ---- reference ------------------------------------------------------------------------------------------------
d = load_cache(RES, "GSE202379"); genes = d["genes"]; C = d["C"]            # donors x ALLT x genes
ti = [ALLT.index(t) for t in TYPES]
prof = C[:, ti, :].sum(0)                                                     # type x gene pooled counts
prof = prof / prof.sum(1, keepdims=True) * 1e6                                # CPM per type
sig_genes, sign = map_signatures(set(genes)); allsig = set(g for s in sig_genes.values() for g in s)
for s, dd in SIGS.items():                                                    # also drop listed names/aliases
    allsig |= set(dd["up"]) | set(dd["down"])
lp = np.log2(prof + 1)
mark = []
for k, t in enumerate(TYPES):
    others = np.delete(lp, k, 0).max(0)
    lfc = lp[k] - others
    ok = (prof[k] > 20) & ~np.isin(genes, list(allsig))
    idx = np.where(ok)[0][np.argsort(-lfc[ok])][:NMARK]
    mark += list(genes[idx])
mark = list(dict.fromkeys(mark))

# ---- bulk -----------------------------------------------------------------------------------------------------
rows = {}
with gzip.open(os.path.join(BULK, "GSE135251_series_matrix.txt.gz"), "rt") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"): rows["gsm"] = [x.strip('"\n') for x in line.split("\t")[1:]]
        if line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"\n') for x in line.split("\t")[1:]]; key = vals[0].split(":")[0]
            rows[key] = [v.split(": ", 1)[1] if ": " in v else v for v in vals]
meta = pd.DataFrame(rows).set_index("gsm"); meta["F"] = meta["fibrosis stage"].astype(float)
meta["NAS"] = pd.to_numeric(meta["nas score"], errors="coerce")
cols = {}
for fn in sorted(glob.glob(os.path.join(BULK, "*.counts.txt.gz"))):
    s = pd.read_csv(fn, sep="\t", header=None, index_col=0)[1]
    cols[os.path.basename(fn).split("_")[0]] = s[~s.index.str.startswith("__")]
counts = pd.DataFrame(cols).loc[:, meta.index]                                # genes x samples
H = pd.read_csv(HGNC, sep="\t", usecols=["symbol", "alias_symbol", "prev_symbol", "ensembl_gene_id"], dtype=str).dropna(subset=["ensembl_gene_id"])
SN = set(genes)
def to_sym(r):
    if r.symbol in SN: return r.symbol
    for col in ("prev_symbol", "alias_symbol"):
        if isinstance(r[col], str):
            for a in r[col].split("|"):
                if a in SN: return a
    return r.symbol
H["snsym"] = H.apply(to_sym, axis=1); e2s = dict(zip(H.ensembl_gene_id, H.snsym))
counts.index = [e2s.get(e.split(".")[0]) for e in counts.index]
counts = counts[counts.index.notna()].groupby(level=0).sum()
cpm = counts / counts.sum(0) * 1e6
common = [g for g in mark if g in cpm.index]
print(f"bulk {cpm.shape}; markers {len(mark)}, in bulk {len(common)}; signature genes excluded from reference: {len(allsig)}")

# ---- NNLS -----------------------------------------------------------------------------------------------------
gi = [list(genes).index(g) for g in common]
A = prof[:, gi].T                                                             # markers x types
w = 1.0 / (A.mean(1) + 1) if WEIGHT else np.ones(A.shape[0])
A_s = A * w[:, None]
B = cpm.loc[common].values * w[:, None]
frac = np.array([nnls(A_s, B[:, j])[0] for j in range(B.shape[1])])
frac = frac / frac.sum(1, keepdims=True)
fr = pd.DataFrame(frac, index=cpm.columns, columns=TYPES); fr["F"] = meta.F.values; fr["NAS"] = meta.NAS.values
fr["CholStel"] = fr["Cholangiocyte"] + fr["Stellate/Fibroblast"]
fr.to_csv(os.path.join(OUT, "gse135251_nnls_fractions.csv"))
# fit quality
pred = A_s @ (frac.T * (B.sum(0) / (A_s @ frac.T).sum(0)))
fitr = [spearmanr(pred[:, j], B[:, j])[0] for j in range(B.shape[1])]
print(f"median per-sample fit Spearman {np.median(fitr):.3f}")
print("mean fractions:", fr[TYPES].mean().round(3).to_dict())
print("by F:"); print(fr.groupby("F")[TYPES + ["CholStel"]].mean().round(3))
val = {t: spearmanr(fr[t], fr.F) for t in TYPES + ["CholStel"]}
for t, r in val.items(): print(f"  {t:22s} rho vs F {r[0]:+.3f} p {r[1]:.1e}")

# ---- signature scores and partial correlation --------------------------------------------------------------------
lc = np.log2(cpm + 1)
def zrows(m): return (m.sub(m.mean(1), axis=0)).div(m.std(1).replace(0, np.nan), axis=0)
def pspear(x, y, Z):
    rx, ry = rankdata(x), rankdata(y); Zr = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    ex = rx - Zr @ np.linalg.lstsq(Zr, rx, rcond=None)[0]; ey = ry - Zr @ np.linalg.lstsq(Zr, ry, rcond=None)[0]
    return spearmanr(ex, ey)
rows = []
rng = np.random.default_rng(0)
for s in SIGORDER:
    g = [x for x in sig_genes[s] if x in lc.index]
    sg = np.array([sign[s][x] for x in g])
    sc = (zrows(lc.loc[g]).mul(sg, axis=0)).mean(0).values
    r0 = spearmanr(sc, fr.F); Z = fr[["Cholangiocyte", "Stellate/Fibroblast"]].values
    r1 = pspear(sc, fr.F.values, Z)
    r2 = pspear(sc, fr.F.values, fr[TYPES].values[:, :-1])                   # all but one fraction (sum-to-1)
    # composition-only expected score: fractions x fixed reference profiles
    gi2 = [list(genes).index(x) for x in g]
    exp = pd.DataFrame(np.log2(frac @ prof[:, gi2] + 1).T, index=g, columns=cpm.columns)
    sce = (zrows(exp).mul(sg, axis=0)).mean(0).values
    rc = spearmanr(sce, sc); rcf = spearmanr(sce, fr.F)
    # R2 of score explained by fractions (linear)
    X = np.column_stack([np.ones(len(sc)), fr[TYPES].values[:, :-1]]); res = sc - X @ np.linalg.lstsq(X, sc, rcond=None)[0]
    r2c = 1 - res.var() / sc.var()
    rows.append(dict(signature=s, n_genes=len(g), rho_F=r0[0], p_F=r0[1], prho_F_adj_cholstel=r1[0], p_adj_cholstel=r1[1],
                     prho_F_adj_all=r2[0], p_adj_all=r2[1], R2_score_by_fractions=r2c,
                     rho_compexpected_vs_observed=rc[0], rho_compexpected_vs_F=rcf[0]))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "gse135251_signature_vs_composition.csv"), index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())

# ---- sensitivity: marker-score covariates instead of NNLS fractions ----------------------------------------------
ms = {}
for k, t in enumerate(TYPES):
    others = np.delete(lp, k, 0).max(0); lfc = lp[k] - others
    ok = (prof[k] > 20) & ~np.isin(genes, list(allsig)) & np.isin(genes, list(lc.index))
    mg = genes[np.where(ok)[0][np.argsort(-lfc[ok])][:25]]
    ms[t] = zrows(lc.loc[mg]).mean(0).values
for t in TYPES: print(f"  marker score {t:22s} rho vs F {spearmanr(ms[t], fr.F)[0]:+.3f}")
rows = []
for s in SIGORDER:
    g = [x for x in sig_genes[s] if x in lc.index]; sg = np.array([sign[s][x] for x in g])
    sc = (zrows(lc.loc[g]).mul(sg, axis=0)).mean(0).values
    Z = np.column_stack([ms["Cholangiocyte"], ms["Stellate/Fibroblast"]])
    Zall = np.column_stack([ms[t] for t in TYPES])
    X = np.column_stack([np.ones(len(sc)), Z]); res = sc - X @ np.linalg.lstsq(X, sc, rcond=None)[0]
    rows.append(dict(signature=s, rho_F=spearmanr(sc, fr.F)[0], prho_adj_markerCS=pspear(sc, fr.F.values, Z)[0],
                     p=pspear(sc, fr.F.values, Z)[1], prho_adj_markerAll=pspear(sc, fr.F.values, Zall)[0],
                     R2_score_by_markerCS=1 - res.var() / sc.var(), rho_score_vs_markerCS=spearmanr(sc, Z.sum(1))[0]))
T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(OUT, "gse135251_signature_vs_markerscores.csv"), index=False); print(T2.round(3).to_string())

# ---- bulk co-expression check of the single-nucleus attribution ---------------------------------------------------
# For each signature gene, which cell type's marker score (25 leave-signature-out markers) does it co-vary with most
# across the 216 biopsies? Compare with the single-nucleus top type. Null: decile-free random expressed genes.
SUPP = os.environ.get("SUPP")
if SUPP:
    S = pd.read_csv(SUPP); M = np.column_stack([rankdata(ms[t]) for t in TYPES])
    def bulk_top(g):
        x = rankdata(lc.loc[g].values); r = [np.corrcoef(x, M[:, k])[0, 1] for k in range(len(TYPES))]
        return TYPES[int(np.argmax(r))], r
    out = []
    for _, r in S.iterrows():
        if r.gene not in lc.index or lc.loc[r.gene].std() == 0: continue
        bt, rr = bulk_top(r.gene)
        out.append(dict(signature=r.signature, gene=r.gene, sn_top=r.top_type, bulk_top=bt,
                        **{f"rho_{t.replace('/','_')}": v for t, v in zip(TYPES, rr)}))
    O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, "gse135251_bulk_coexpression_attribution.csv"), index=False)
    O["sn_CS"] = O.sn_top.isin(["Cholangiocyte", "Stellate/Fibroblast"]); O["bulk_CS"] = O.bulk_top.isin(["Cholangiocyte", "Stellate/Fibroblast"])
    print("exact top-type agreement:", round((O.sn_top == O.bulk_top).mean(), 3), "n", len(O))
    print(pd.crosstab(O.sn_CS, O.bulk_CS))
    print(O.groupby("signature")[["sn_CS", "bulk_CS"]].mean().round(3))
    # null: random expressed genes, how often is bulk_top chol/stel?
    rng = np.random.default_rng(0)
    pool = [g for g in lc.index if g in SN and cpm.loc[g].mean() > 1 and g not in allsig]
    nb = [bulk_top(g)[0] in ("Cholangiocyte", "Stellate/Fibroblast") for g in rng.choice(pool, 2000, replace=False)]
    print("null bulk chol+stel fraction (2000 random expressed genes):", round(np.mean(nb), 3))
    from scipy.stats import fisher_exact
    print("Fisher sn_CS vs bulk_CS:", fisher_exact(pd.crosstab(O.sn_CS, O.bulk_CS).values))
