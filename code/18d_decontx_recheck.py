"""18d - paper checks on raw vs DecontX counts from data/summaries.npz:
(1) argmax attribution vs decile-matched null (10,000 sets); (2) apportioned chol+stellate and hepatocyte share
(share of each patient's counts of the gene by cell type, averaged over patients - here pooled per patient from all
nuclei); (3) hepatocyte pseudobulk score vs F (38 staged patients), all genes and hepatocyte-native genes (native =
top type in the raw data); (4) contamination fraction by cell type and its relation to stage.
Usage: python -I 18d_decontx_recheck.py <data_dir> <results_dir> <out_dir>"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from revision_common import TYPES, SIGORDER, map_signatures, decile_sampler, null_sets
DATA, RES, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
S = np.load(os.path.join(DATA, "summaries.npz"), allow_pickle=True)
genes, pats, TT = S["genes"].astype(str), S["pats"].astype(str), list(S["types"].astype(str))
meta = pd.read_csv(os.path.join(RES, "sample_metadata.csv"))
pm = meta.groupby("patient_id").agg(F=("F_stage", "first"), status=("disease_status", "first"))
staged = [p for p in pats if p in pm.index and pd.notna(pm.loc[p, "F"]) and pm.loc[p, "status"] in ("NAFLD", "NASH w/o cirrhosis", "NASH with cirrhosis")]
si = [list(pats).index(p) for p in staged]; F = pm.loc[staged, "F"].values; print("staged", len(staged))
ob = pd.DataFrame({"z": S["z"].astype(str), "pid": S["pid"].astype(str), "theta": S["theta"]})
th = ob.groupby("z").theta.agg(["median", "mean"]).round(3); print(th); th.to_csv(os.path.join(OUT, "decontx_theta_by_type.csv"))
hp = ob[ob.z == "Hepatocyte"].groupby("pid").theta.mean().reindex(staged)
r_th = spearmanr(hp, F); print("hepatocyte contamination vs F", r_th)
sig, sign = map_signatures(set(genes)); gidx = {g: i for i, g in enumerate(genes)}
iC, iS, iH = TT.index("Cholangiocyte"), TT.index("Stellate/Fibroblast"), TT.index("Hepatocyte")
rows, hrows = [], []
for lab in ("raw", "decontX"):
    means = S[f"{lab}_lsum"][:7] / S[f"{lab}_n"][:7, None]
    top = means.argmax(0); cs = np.isin(top, [iC, iS])
    overall = S[f"{lab}_ltot"] / S[f"{lab}_n"].sum(); dec, by_dec = decile_sampler(overall); rng = np.random.default_rng(0)
    cs_share = (S[f"{lab}_csum"][iC] + S[f"{lab}_csum"][iS]) / np.maximum(S[f"{lab}_csum"].sum(0), 1e-12)
    h_share = S[f"{lab}_csum"][iH] / np.maximum(S[f"{lab}_csum"].sum(0), 1e-12)
    if lab == "raw": top_raw = top.copy()
    for s in SIGORDER:
        gi = np.array([gidx[g] for g in sig[s]]); nidx = null_sets(gi, dec, by_dec, rng)
        o, nl = cs[gi].mean(), cs[nidx].mean(1); oa, na = cs_share[gi].mean(), cs_share[nidx].mean(1)
        rows.append(dict(counts=lab, signature=s, n=len(gi), argmax_cs=o, null_argmax=nl.mean(), p_argmax=(1 + (nl >= o).sum()) / (1 + len(nl)),
                         pooled_share_cs=oa, null_share=na.mean(), p_share=(1 + (na >= oa).sum()) / (1 + len(na)), pooled_share_hep=h_share[gi].mean()))
    HP = pd.DataFrame(S[f"{lab}_hep"][si], index=staged, columns=genes)
    LC = np.log2(HP.div(HP.sum(1), axis=0) * 1e6 + 1)
    for s in SIGORDER:
        for gl_lab, gl in (("all", sig[s]), ("hepatocyte-native", [g for g in sig[s] if top_raw[gidx[g]] == iH])):
            gl = [g for g in gl if LC[g].std() > 0]
            if len(gl) < 3: hrows.append(dict(counts=lab, signature=s, genes=gl_lab, n=len(gl))); continue
            Z = (LC[gl] - LC[gl].mean()) / LC[gl].std(); sc = (Z * pd.Series({g: sign[s][g] for g in gl})).mean(1)
            r, p = spearmanr(sc, F); hrows.append(dict(counts=lab, signature=s, genes=gl_lab, n=len(gl), rho=r, p=p))
    # how much of each signature gene's hepatocyte signal was removed
    if lab == "decontX":
        rem = 1 - S["decontX_csum"][iH] / np.maximum(S["raw_csum"][iH], 1e-12)
        for s in SIGORDER:
            gi = np.array([gidx[g] for g in sig[s]]); print(f"{s}: median share of hepatocyte counts removed {np.median(rem[gi]):.3f}; genome median {np.nanmedian(rem[S['raw_csum'][iH] > 100]):.3f}")
R, H = pd.DataFrame(rows), pd.DataFrame(hrows)
R.to_csv(os.path.join(OUT, "decontx_attribution.csv"), index=False); H.to_csv(os.path.join(OUT, "decontx_hepatocyte_score_vs_F.csv"), index=False)
pd.set_option("display.width", 250); print(R.round(4).to_string()); print(H.round(4).to_string())
