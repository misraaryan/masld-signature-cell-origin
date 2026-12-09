"""
09b_replication_localisation.py - replication of the headline localisation result (07, sections 1-3) in GSE244832.
Exactly the 07 procedure on the replication atlas (09): mean log-normalised expression (normalize_total 1e4 + log1p)
of every gene per broad cell type over all nuclei of the 7 types (Cycling / Smooth muscle excluded); top type and
specificity (top mean / sum over types); the same Govaere 25 / Moylan 62 / Pantano 26 symbol lists and alias rules;
chi-square of signature x top type with a 10,000-permutation p (signature labels shuffled across genes; seed 0);
10,000 random gene sets matched gene-for-gene on overall-mean-expression decile over all genes in the replication
atlas (same rng stream order as 07: permutation first, then null). Per-gene agreement with the GSE202379 discovery
call (results/signature_localisation_genes.csv): fraction of genes with the same top type and Cohen's kappa over the
7 types, per signature, pooled over unique signature genes, and genome-wide (all genes in both cohorts) as a baseline.
Outputs: results/replication_localisation.csv (per-signature summary + null test, both cohorts side by side),
results/replication_localisation_genes.csv, results/replication_gene_agreement.csv,
results/paper_figures/FigS_replication.(pdf|png)
Usage: python -I 09b_replication_localisation.py <results_dir> [label column; default cell_type_broad]
Sensitivity: label column cell_type_broad_smc_excluded (SMC-like mesenchymal cluster excluded) -> *_smc_excluded.csv
"""
import sys, os, time, json, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import chi2_contingency
from sklearn.metrics import cohen_kappa_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RES = sys.argv[1]
LABCOL = sys.argv[2] if len(sys.argv) > 2 else "cell_type_broad"  # sensitivity: cell_type_broad_smc_excluded
SUF = "" if LABCOL == "cell_type_broad" else "_" + LABCOL.replace("cell_type_broad_", "")
ATLAS = os.environ.get("GSE244832_ATLAS", "data/GSE244832/processed/gse244832_atlas.h5ad")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
SEED, NNULL = 0, 10000
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
def slug(t): return t.replace("/", "_")

# --- signature lists and aliases: copied verbatim from 07_signature_localisation.py ---
SIGS = {
 "Govaere2020": {"up": ["AKR1B10", "ANKRD29", "CCL20", "CFAP221", "CLIC6", "COL1A1", "COL1A2", "DTNA", "DUSP8",
                        "EPB41L4A", "FERMT1", "GDF15", "HECW1", "IL32", "ITGBL1", "LTBP2", "PDGFA", "PLPP4", "RGS4",
                        "SCTR", "STMN2", "THY1", "TNFRSF12A", "TYMS"], "down": ["HSD17B14"]},
 "Pantano2021": {"up": ["AKR1B1", "AL035706.1", "ARL4C", "ARRDC2", "BTG2", "COL4A1", "COL4A2", "CYTOR", "EHD4",
                        "ERVW-1", "FTOP1", "GSN", "HTR2A", "IER5", "IL27RA", "INMT", "LINC01725", "LPAL2", "NFKB2",
                        "PKM", "S100A4", "SOX5", "TPM4", "TRBC2", "VIM", "XYLB"], "down": [], "unsigned": True},
 "Moylan2014": {"up": ["ANTXR1", "AQP1", "BICC1", "C7", "CD24", "CLDN11", "COL1A2", "COL3A1", "COL4A1", "CXCL6", "DCN",
                       "DKK3", "DPT", "EFEMP1", "EPCAM", "EPHA3", "FBN1", "GEM", "ID4", "IGFBP7", "ITGBL1", "JAG1", "LUM",
                       "MSRB3", "PLCXD3", "THBS2", "FLRT2", "STMN2", "LAMA2", "C1orf198", "SOX4", "MGP", "TAGLN", "DCDC2",
                       "ANK3", "FSTL1", "PDGFD", "GLS", "CYBRD1", "EFEMP2", "VCAN", "GLT8D2", "FXYD2", "CHST9", "COL6A3",
                       "PNMA1", "NALCN", "BCL2", "NEXN", "SOX9", "CLDN10", "FBLN5", "COL14A1", "TAX1BP3", "COL1A1",
                       "CCDC146", "LBH", "LIMA1", "SRPX", "C12orf75", "EHF", "MAP1B"], "down": []},
}
ALIASES = {"PLPP4": ["PPAPDC1A"], "PPAPDC1A": ["PLPP4"], "CYTOR": ["LINC00152"], "LINC00152": ["CYTOR"],
           "C12orf75": ["OCC1"], "C1orf198": [], "FTOP1": ["FTO-IT1"], "CFAP221": ["PCDP1"],
           "ANKRD29": [], "AL035706.1": [], "LINC01725": [], "ERVW-1": ["ERVWE1"], "TRBC2": ["TRBC1"]}
LAB = {"Govaere2020": "Govaere 2020", "Moylan2014": "Moylan 2014", "Pantano2021": "Pantano 2021"}

# ---- per-type mean of log-normalised expression -------------------------------------------------------------
A = ad.read_h5ad(ATLAS)
genes = pd.Index(A.var_names); X = A.X.tocsr(); ct = A.obs[LABCOL].astype(str).values; del A
tix = np.array([TYPES.index(c) if c in TYPES else -1 for c in ct]); ok = tix >= 0
G = sp.csr_matrix((np.ones(ok.sum(), np.float32), (tix[ok], np.where(ok)[0])), shape=(len(TYPES), len(ct)))
sums = np.asarray((G @ X).todense())
MEAN = pd.DataFrame({t: sums[i] / max((tix == i).sum(), 1) for i, t in enumerate(TYPES)}, index=genes)
overall = np.asarray(X.mean(0)).ravel(); del X
log(f"replication mean matrix {MEAN.shape}; nuclei per type " + json.dumps({t: int((ct == t).sum()) for t in TYPES})
    + f"; excluded (other labels): {int((~ok).sum())}")
SPEC = MEAN.max(1) / MEAN.sum(1).replace(0, np.nan); TOP = MEAN.idxmax(1)

# ---- map symbols ------------------------------------------------------------------------------------------
mapping, sig_genes, sign = [], {}, {}
for s, d in SIGS.items():
    gl, sg = [], {}
    for direction in ("up", "down"):
        for g in d[direction]:
            hit = g if g in genes else next((a for a in ALIASES.get(g, []) if a in genes), None)
            mapping.append({"signature": s, "gene": g, "mapped_to": hit or "", "found": hit is not None})
            if hit and hit not in gl:
                gl.append(hit); sg[hit] = -1.0 if direction == "down" else 1.0
    sig_genes[s], sign[s] = gl, sg
MAP = pd.DataFrame(mapping)
for s in SIGS:
    mm = MAP[MAP.signature == s]
    log(f"{s}: listed {len(mm)}, found {int(mm.found.sum())}; not found: {list(mm.loc[~mm.found, 'gene'])}")

rows = []
for s, gl in sig_genes.items():
    for g in gl:
        r = {"signature": s, "gene": g, "top_type": TOP[g], "specificity": SPEC[g], "overall_mean": overall[genes.get_loc(g)]}
        r.update({f"mean_{slug(t)}": MEAN.loc[g, t] for t in TYPES}); rows.append(r)
LOC = pd.DataFrame(rows); LOC.round(4).to_csv(os.path.join(RES, f"replication_localisation_genes{SUF}.csv"), index=False)
comp = pd.crosstab(LOC.signature, LOC.top_type).reindex(columns=TYPES, fill_value=0).reindex(list(SIGS))
log("replication source composition:\n" + comp.to_string())

# ---- chi-square + permutation (same rng stream as 07) ----------------------------------------------------------
obs_tab = comp.loc[:, comp.sum(0) > 0]; chi_obs, chi_p_asym = chi2_contingency(obs_tab)[:2]
rng = np.random.default_rng(SEED); lab, tops = LOC.signature.values.copy(), LOC.top_type.values; cnt_ge = 0
for _ in range(NNULL):
    tab = pd.crosstab(rng.permutation(lab), tops); tab = tab.loc[:, tab.sum(0) > 0]
    if chi2_contingency(tab)[0] >= chi_obs: cnt_ge += 1
chi_p_perm = (cnt_ge + 1) / (NNULL + 1)
log(f"replication chi-square: chi2={chi_obs:.2f}, asymptotic p={chi_p_asym:.4g}, permutation p={chi_p_perm:.4g}")

# ---- decile-matched random-gene null ----------------------------------------------------------------------------
dec = pd.qcut(pd.Series(overall, index=genes).rank(method="first"), 10, labels=False)
top_idx = TOP.map({t: i for i, t in enumerate(TYPES)}).values
by_dec = {d: np.where(dec.values == d)[0] for d in range(10)}
CS = [TYPES.index("Cholangiocyte"), TYPES.index("Stellate/Fibroblast")]
null_rows = []
for s, gl in sig_genes.items():
    gi = np.array([genes.get_loc(g) for g in gl]); d_s = dec.values[gi]
    obs_frac = np.array([(top_idx[gi] == k).mean() for k in range(len(TYPES))]); obs_cs = np.isin(top_idx[gi], CS).mean()
    null = np.zeros((NNULL, len(TYPES))); null_cs = np.zeros(NNULL)
    for i in range(NNULL):
        pick = np.concatenate([rng.choice(by_dec[d], (d_s == d).sum(), replace=False) for d in range(10) if (d_s == d).any()])
        tt = top_idx[pick]; null[i] = np.bincount(tt, minlength=len(TYPES)) / len(pick); null_cs[i] = np.isin(tt, CS).mean()
    r = {"signature": s, "n_genes": len(gl), "obs_frac_chol_or_stellate": obs_cs, "null_mean_chol_or_stellate": null_cs.mean(),
         "fold_vs_null": obs_cs / null_cs.mean() if null_cs.mean() > 0 else np.nan,
         "p_chol_or_stellate": (1 + (null_cs >= obs_cs).sum()) / (1 + NNULL)}
    for k, t in enumerate(TYPES):
        r[f"obs_frac_{slug(t)}"] = obs_frac[k]; r[f"null_mean_{slug(t)}"] = null[:, k].mean()
        r[f"p_{slug(t)}"] = (1 + (null[:, k] >= obs_frac[k]).sum()) / (1 + NNULL)
    null_rows.append(r)
REP = pd.DataFrame(null_rows)
REP["chi2_signature_x_source"] = chi_obs; REP["chi2_p_asymptotic"] = chi_p_asym; REP["chi2_p_perm"] = chi_p_perm

# ---- side-by-side with discovery ----------------------------------------------------------------------------------
DISC = pd.read_csv(os.path.join(RES, "signature_localisation_null.csv")).set_index("signature")
DG = pd.read_csv(os.path.join(RES, "signature_localisation_genes.csv"))
out = []
for _, r in REP.iterrows():
    s = r.signature; d = DISC.loc[s]
    row = {"signature": s, "cohort": "GSE244832 (replication)"}; row.update(r.to_dict()); out.append(row)
    drow = {"signature": s, "cohort": "GSE202379 (discovery)"}; drow.update(d.to_dict()); out.append(drow)
OUT = pd.DataFrame(out)
# discovery chi-square from the 07 log is not in a csv; leave NaN for discovery rows
OUT.round(5).to_csv(os.path.join(RES, f"replication_localisation{SUF}.csv"), index=False)
log("replication vs discovery:\n" + OUT[["signature", "cohort", "n_genes", "obs_frac_chol_or_stellate", "null_mean_chol_or_stellate",
                                          "fold_vs_null", "p_chol_or_stellate", "obs_frac_Cholangiocyte", "p_Cholangiocyte",
                                          "obs_frac_Stellate_Fibroblast", "p_Stellate_Fibroblast", "obs_frac_Hepatocyte", "p_Hepatocyte"]].round(4).to_string())

# ---- per-gene agreement -----------------------------------------------------------------------------------------
agr = []
mg = DG[["signature", "gene", "top_type"]].merge(LOC[["signature", "gene", "top_type"]], on=["signature", "gene"], how="outer",
                                                  suffixes=("_disc", "_rep"), indicator=True)
mg.to_csv(os.path.join(RES, f"replication_gene_calls_merged{SUF}.csv"), index=False)
def agree(sub, name):
    b = sub[sub._merge == "both"]
    k = cohen_kappa_score(b.top_type_disc, b.top_type_rep, labels=TYPES) if len(b) > 1 else np.nan
    cs_d = b.top_type_disc.isin(["Cholangiocyte", "Stellate/Fibroblast"]); cs_r = b.top_type_rep.isin(["Cholangiocyte", "Stellate/Fibroblast"])
    return {"set": name, "n_genes_both": len(b), "n_disc_only": int((sub._merge == "left_only").sum()),
            "n_rep_only": int((sub._merge == "right_only").sum()), "frac_same_top_type": (b.top_type_disc == b.top_type_rep).mean(),
            "cohen_kappa_7types": k, "frac_same_chol_or_stellate_binary": (cs_d == cs_r).mean(),
            "cohen_kappa_chol_or_stellate_binary": cohen_kappa_score(cs_d, cs_r) if len(b) > 1 else np.nan,
            "mismatched_genes": "; ".join(f"{g}:{a}->{c}" for g, a, c in b.loc[b.top_type_disc != b.top_type_rep, ["gene", "top_type_disc", "top_type_rep"]].values)}
for s in SIGS: agr.append(agree(mg[mg.signature == s], s))
agr.append(agree(mg.drop_duplicates("gene"), "All signature genes (unique)"))
# genome-wide baseline: every gene present in both cohorts
dall = pd.read_csv(os.path.join(RES, "signature_localisation", "all_genes_mean_expr_by_celltype.csv.gz"), index_col=0)
common = dall.index.intersection(TOP.index)
gw = pd.DataFrame({"signature": "genome", "gene": common, "top_type_disc": dall.loc[common, "top_type"].values,
                   "top_type_rep": TOP[common].values, "_merge": "both"})
agr.append(agree(gw, f"Genome-wide baseline (all {len(common):,} shared genes)") | {"mismatched_genes": ""})
AGR = pd.DataFrame(agr); AGR.round(4).to_csv(os.path.join(RES, f"replication_gene_agreement{SUF}.csv"), index=False)
log("agreement:\n" + AGR.drop(columns="mismatched_genes").round(3).to_string())
for _, r in AGR.iterrows():
    if r.mismatched_genes: log(f"  {r.set} mismatches: {r.mismatched_genes}")

if SUF:
    log("sensitivity run: no figure"); sys.exit(0)
# ---- figure (Fig3 style) ----------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
COL = {"Hepatocyte": "#E69F00", "Cholangiocyte": "#56B4E9", "Endothelial": "#009E73", "T/NK": "#CC79A7",
       "Kupffer/Macrophage": "#0072B2", "Stellate/Fibroblast": "#D55E00", "B/Plasma": "#7F7F7F"}
SHORT = {"Kupffer/Macrophage": "Kupffer/Mac.", "Stellate/Fibroblast": "Stellate/Fib."}
dcomp = pd.read_csv(os.path.join(RES, "signature_source_composition.csv"), index_col=0)
sigs = ["Govaere2020", "Moylan2014", "Pantano2021"]
bars, labels, ann, ypos, y = [], [], [], [], 0.0
for s in sigs:
    for coh, c_, nt in (("discovery", dcomp.loc[s, TYPES], DISC.loc[s]), ("replication", comp.loc[s, TYPES], REP.set_index("signature").loc[s])):
        bars.append(c_ / c_.sum() * 100); ypos.append(y); y += 0.8
        labels.append(f"{LAB[s]} (n = {int(c_.sum())})\n" + ("GSE202379 (disc.)" if coh == "discovery" else "GSE244832 (repl.)"))
        p = nt["p_chol_or_stellate"]; ann.append(f"{nt['obs_frac_chol_or_stellate']*100:.0f}%, " + ("p < 0.001" if p <= 1.5e-4 else f"p = {p:.2f}"))
    y += 0.45
for coh, nt in (("GSE202379", DISC), ("GSE244832", REP.set_index("signature"))):
    nm = pd.Series({t: nt[f"null_mean_{slug(t)}"].mean() for t in TYPES}); bars.append(nm / nm.sum() * 100); ypos.append(y); y += 0.8
    labels.append(f"Random gene sets\n(decile-matched, {coh})")
    ann.append(f"{(nm['Cholangiocyte'] + nm['Stellate/Fibroblast']) / nm.sum() * 100:.0f}%")
B = pd.DataFrame(bars, columns=TYPES)
fig, ax = plt.subplots(figsize=(3.5, 4.2)); left = np.zeros(len(B))
for t in TYPES:
    ax.barh(ypos, B[t].values, left=left, color=COL[t], edgecolor="white", lw=0.4, height=0.68, label=SHORT.get(t, t)); left += B[t].values
for yy, a_ in zip(ypos, ann): ax.text(101, yy, a_, va="center", ha="left", fontsize=6)
ax.text(101, -0.75, "Chol.+Stel.", fontsize=6, ha="left", va="center", style="italic")
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=6.2); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Signature genes by highest-expressing cell type (%)")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.4, -0.1), frameon=False, fontsize=6, handlelength=1, columnspacing=0.8)
OUTF = os.path.join(RES, "paper_figures")
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUTF, f"FigS_replication.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
log("saved FigS_replication; done")
