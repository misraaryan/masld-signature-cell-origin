"""
14_replication_downsample.py - revision step 4: is the GSE244832 replication driven by its high stellate share?
GSE244832 has 10.8% stellate/fibroblast nuclei (5,851/54,000) vs 3.6% in the discovery atlas. Per donor, stellate
nuclei are randomly downsampled so that they make up 3.6% of that donor's nuclei (donors already at or below 3.6%
are left unchanged), 100 times (seeds 0-99). After each draw: (i) argmax localisation as in 07/09b (mean
log-normalised expression per type over all retained nuclei of the 7 types; only the stellate mean changes) ->
chol+stellate fraction per signature and decile-matched null (2,000 sets, fixed across draws) -> fold and p;
(ii) abundance-weighted share of bulk signal as in 11 -> chol+stellate and hepatocyte share, fold and p vs the same
null sets. Reported: median and range over the 100 draws, next to the un-downsampled values.
Outputs: results/revision/replication_downsample.csv (summary), replication_downsample_draws.csv (every draw)
Usage: python -I 14_replication_downsample.py <results_dir>
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from revision_common import TYPES, ALLT, CS, SIGORDER, REP_PROC, map_signatures, decile_sampler, null_sets

warnings.filterwarnings("ignore")
RES = sys.argv[1]; OUT = os.path.join(RES, "revision")
TARGET, NDRAW, NNULL_DS = 0.036, 100, 2000
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
pd.set_option("display.width", 250)

lab = ad.read_h5ad(os.path.join(REP_PROC, "gse244832_atlas.h5ad"), backed="r").obs[["donor", "group", "cell_type_broad"]].copy()
q = ad.read_h5ad(os.path.join(REP_PROC, "gse244832_qc_filtered.h5ad")); assert (q.obs_names == lab.index).all()
genes = pd.Index(q.var_names); Xr = q.X.tocsr().astype(np.float32); del q
ct = lab.cell_type_broad.astype(str).values; ct = np.where(np.isin(ct, TYPES), ct, "Other")
donor = lab.donor.astype(str).values; donors = pd.unique(donor)
lib = np.asarray(Xr.sum(1)).ravel(); lib[lib == 0] = 1
Xl = Xr.copy(); Xl.data = np.log1p(Xl.data * np.repeat((1e4 / lib).astype(np.float32), np.diff(Xl.indptr)))
overall = np.asarray(Xl.mean(0)).ravel()
iS = ALLT.index("Stellate/Fibroblast"); iC = ALLT.index("Cholangiocyte"); iH = ALLT.index("Hepatocyte")
is_s = ct == "Stellate/Fibroblast"

# fixed parts: per-type log-norm sums (7 types) and per donor x type raw counts, excluding stellate
tix = np.array([ALLT.index(c) for c in ct]); d_ix = pd.Index(donors).get_indexer(donor)
G = sp.csr_matrix((np.ones(len(ct), np.float32), (tix, np.arange(len(ct)))), shape=(len(ALLT), len(ct)))
LSUM = np.asarray((G @ Xl).todense()); NT = np.bincount(tix, minlength=len(ALLT)).astype(float)
key = d_ix * len(ALLT) + tix
G2 = sp.csr_matrix((np.ones(len(ct), np.float32), (key, np.arange(len(ct)))), shape=(len(donors) * len(ALLT), len(ct)))
C = np.asarray((G2 @ Xr).todense()).reshape(len(donors), len(ALLT), -1)
XlS, XrS, dS = Xl[is_s], Xr[is_s], d_ix[is_s]; del Xl, Xr

sig_genes, _ = map_signatures(genes); SGI = {s: np.array([genes.get_loc(g) for g in sig_genes[s]]) for s in SIGORDER}
dec, by_dec = decile_sampler(overall); rng0 = np.random.default_rng(0)
NS = {s: null_sets(SGI[s], dec, by_dec, rng0, NNULL_DS) for s in SIGORDER}

ntot = np.bincount(d_ix, minlength=len(donors)); nst = np.bincount(dS, minlength=len(donors))
keep_n = np.minimum(nst, np.round(TARGET * (ntot - nst) / (1 - TARGET)).astype(int))
log("stellate nuclei per donor (before -> after): " + ", ".join(f"{d}:{a}->{b}" for d, a, b in zip(donors, nst, keep_n)))
log(f"stellate share before {nst.sum() / ntot.sum():.3%}, after {keep_n.sum() / (ntot.sum() - nst.sum() + keep_n.sum()):.3%}")


def stats(LS, NTT, CC):
    mean = LS[:len(TYPES)] / NTT[:len(TYPES), None]       # 7 lineages only (Other excluded, as in 07)
    top = mean.argmax(0); cs_arg = np.isin(top, [TYPES.index(c) for c in CS]).astype(float)
    tot = CC.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, CC / tot, np.nan)
    F = np.nanmean(f, 0); wcs, wh = F[iC] + F[iS], F[iH]
    out = {}
    for s in SIGORDER:
        gi, nidx = SGI[s], NS[s]
        oa, ow, oh = cs_arg[gi].mean(), np.nanmean(wcs[gi]), np.nanmean(wh[gi])
        na, nw = cs_arg[nidx].mean(1), np.nanmean(wcs[nidx], 1)
        out[s] = {"argmax_chol_stellate": oa, "argmax_fold": oa / na.mean(), "argmax_p": (1 + (na >= oa).sum()) / (1 + len(na)),
                  "weighted_chol_stellate": ow, "weighted_hepatocyte": oh, "weighted_fold": ow / nw.mean(),
                  "weighted_p": (1 + (nw >= ow).sum()) / (1 + len(nw)),
                  "weighted_cs_gt_hep": bool(ow > oh)}
    return out

draws = []
base = stats(LSUM, NT, C)
for s in SIGORDER: draws.append({"draw": "full data", "signature": s, **base[s]})
for k in range(NDRAW):
    rng = np.random.default_rng(k); pick = []
    for di in range(len(donors)):
        idx = np.where(dS == di)[0]
        pick.append(rng.choice(idx, keep_n[di], replace=False) if len(idx) > keep_n[di] else idx)
    pick = np.sort(np.concatenate(pick))
    LS = LSUM.copy(); LS[iS] = np.asarray(XlS[pick].sum(0)).ravel(); NTT = NT.copy(); NTT[iS] = len(pick)
    CC = C.copy(); Gd = sp.csr_matrix((np.ones(len(pick), np.float32), (dS[pick], np.arange(len(pick)))), shape=(len(donors), len(pick)))
    CC[:, iS, :] = np.asarray((Gd @ XrS[pick]).todense())
    st = stats(LS, NTT, CC)
    for s in SIGORDER: draws.append({"draw": k, "signature": s, **st[s]})
D = pd.DataFrame(draws); D.round(5).to_csv(os.path.join(OUT, "replication_downsample_draws.csv"), index=False)
dd = D[D.draw != "full data"]; rows = []
for s in SIGORDER:
    x = dd[dd.signature == s]; b = base[s]; r = {"signature": s, "n_draws": len(x)}
    for c in ("argmax_chol_stellate", "argmax_fold", "argmax_p", "weighted_chol_stellate", "weighted_hepatocyte", "weighted_fold", "weighted_p"):
        r[f"{c}_full"] = b[c]; r[f"{c}_median"] = x[c].median(); r[f"{c}_min"] = x[c].min(); r[f"{c}_max"] = x[c].max()
    r["frac_draws_weighted_cs_gt_hep"] = x.weighted_cs_gt_hep.mean(); r["frac_draws_argmax_p_lt_0.05"] = (x.argmax_p < 0.05).mean()
    r["frac_draws_weighted_p_lt_0.05"] = (x.weighted_p < 0.05).mean(); rows.append(r)
R = pd.DataFrame(rows); R.round(4).to_csv(os.path.join(OUT, "replication_downsample.csv"), index=False)
log("DOWNSAMPLE SUMMARY\n" + R.round(3).T.to_string())
log("done")
