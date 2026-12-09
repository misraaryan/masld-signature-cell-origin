"""
07_signature_localisation.py - where do published bulk-tissue MASLD fibrosis signatures come from at
single-nucleus resolution? (GSE202379, 97,963 nuclei)

Signatures: Govaere 2020 (25 genes, signed), Pantano 2021 (26, unsigned), Moylan 2014 (62 table symbols from 64 probe sets, all up).
1. Map symbols (aliases) to this dataset; report genes not found.
2. Localisation: mean log-normalised expression (normalize_total 1e4 + log1p, all nuclei) of each gene per broad
   cell type (7 types; 'Cycling' excluded because it is a state, not a lineage); top cell type; specificity =
   top-type mean / sum over types. Stacked bar of source composition, heatmap (row z-score) grouped by
   signature. Chi-square of signature x source type with a 10,000-permutation p (labels shuffled across genes);
   pairwise Jaccard overlap.
3. Random-gene null: 10,000 random sets of the same size, matched gene-for-gene on overall mean-expression
   decile (all 29,191 genes passed QC: detected in >=10 nuclei). Empirical one-sided p (with +1 correction)
   that the fraction of genes whose top type is cholangiocyte-or-stellate (and each type separately) is at
   least the observed one.
4. Ambient-robust scoring: per cell type, score each signature with only its 'native' genes (top type = that
   cell type) on the staged-patient pseudobulk (log-CPM, z across patients, signed mean); Spearman rho with F,
   BH across cell types (per signature), next to the all-gene score.
5. Hepatocyte-enriched filter of the hepatocyte F-trend DE genes (from 06): hepatocyte mean >= 2x max of other
   types OR specificity >= 0.5.
6. Background figure: patient-level all-gene signature score per cell type across Healthy, F0-1, F2, F3, F4,
   End-stage (all-patient pseudobulk).
Usage: python -I 07_signature_localisation.py <results_dir>
"""
import sys, os, time, threading, warnings, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp, psutil
from scipy.stats import spearmanr, chi2_contingency
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
PBD = os.path.join(RES, "pseudobulk")
OUT = os.path.join(RES, "signature_localisation"); os.makedirs(OUT, exist_ok=True)
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
PB_TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast"]
COLORS = {"Hepatocyte": "#8c6d31", "Cholangiocyte": "#e6550d", "Endothelial": "#3182bd", "T/NK": "#31a354",
          "Kupffer/Macrophage": "#756bb1", "Stellate/Fibroblast": "#d62728", "B/Plasma": "#969696"}
SEED, NNULL = 0, 10000

SIGS = {
 "Govaere2020": {"up": ["AKR1B10", "ANKRD29", "CCL20", "CFAP221", "CLIC6", "COL1A1", "COL1A2", "DTNA", "DUSP8",
                        "EPB41L4A", "FERMT1", "GDF15", "HECW1", "IL32", "ITGBL1", "LTBP2", "PDGFA", "PLPP4", "RGS4",
                        "SCTR", "STMN2", "THY1", "TNFRSF12A", "TYMS"], "down": ["HSD17B14"]},
 "Pantano2021": {"up": ["AKR1B1", "AL035706.1", "ARL4C", "ARRDC2", "BTG2", "COL4A1", "COL4A2", "CYTOR", "EHD4",
                        "ERVW-1", "FTOP1", "GSN", "HTR2A", "IER5", "IL27RA", "INMT", "LINC01725", "LPAL2", "NFKB2",
                        "PKM", "S100A4", "SOX5", "TPM4", "TRBC2", "VIM", "XYLB"], "down": [], "unsigned": True},
 # Moylan 2014: the 62 gene symbols listed in the published table (PMC3982589, Table 2); the signature has 64
 # Affymetrix probe sets, but some table rows carry only probe IDs with no gene symbol, so 62 symbols are used.
 "Moylan2014": {"up": ["ANTXR1", "AQP1", "BICC1", "C7", "CD24", "CLDN11", "COL1A2", "COL3A1", "COL4A1", "CXCL6", "DCN",
                       "DKK3", "DPT", "EFEMP1", "EPCAM", "EPHA3", "FBN1", "GEM", "ID4", "IGFBP7", "ITGBL1", "JAG1", "LUM",
                       "MSRB3", "PLCXD3", "THBS2", "FLRT2", "STMN2", "LAMA2", "C1orf198", "SOX4", "MGP", "TAGLN", "DCDC2",
                       "ANK3", "FSTL1", "PDGFD", "GLS", "CYBRD1", "EFEMP2", "VCAN", "GLT8D2", "FXYD2", "CHST9", "COL6A3",
                       "PNMA1", "NALCN", "BCL2", "NEXN", "SOX9", "CLDN10", "FBLN5", "COL14A1", "TAX1BP3", "COL1A1",
                       "CCDC146", "LBH", "LIMA1", "SRPX", "C12orf75", "EHF", "MAP1B"], "down": []},
}
# known aliases (old symbol -> alternatives); only used if the listed symbol is absent
ALIASES = {"PLPP4": ["PPAPDC1A"], "PPAPDC1A": ["PLPP4"], "CYTOR": ["LINC00152"], "LINC00152": ["CYTOR"],
           "C12orf75": ["OCC1"], "C1orf198": [], "FTOP1": ["FTO-IT1"], "CFAP221": ["PCDP1"],
           "ANKRD29": [], "AL035706.1": [], "LINC01725": [], "ERVW-1": ["ERVWE1"], "TRBC2": ["TRBC1"]}

proc = psutil.Process(); PEAK = [0]; T0 = time.time()
def _watch():
    while True:
        PEAK[0] = max(PEAK[0], proc.memory_info().rss); time.sleep(0.5)
threading.Thread(target=_watch, daemon=True).start()
def log(m): print(f"[{time.time()-T0:6.0f}s] [mem {proc.memory_info().rss/1e9:.2f}/peak {PEAK[0]/1e9:.2f} GB] {m}", flush=True)
def slug(t): return t.replace("/", "_")

# ---- mean log-normalised expression per broad type (all genes) -------------------------------------------
obs = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[["cell_type_broad"]].copy()
q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"))
assert (q.obs_names == obs.index).all()
genes = pd.Index(q.var_names); X = q.X.tocsr(); del q
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
X.data = np.log1p(X.data * np.repeat((1e4 / lib).astype(np.float32), np.diff(X.indptr)))  # in place
ct = obs["cell_type_broad"].astype(str).values
tix = np.array([TYPES.index(c) if c in TYPES else -1 for c in ct]); ok = tix >= 0
G = sp.csr_matrix((np.ones(ok.sum(), np.float32), (tix[ok], np.where(ok)[0])), shape=(len(TYPES), len(ct)))
sums = np.asarray((G @ X).todense())
M = {t: sums[i] / max((tix == i).sum(), 1) for i, t in enumerate(TYPES)}  # no row copies (memory)
overall = np.asarray(X.mean(0)).ravel()
del X
MEAN = pd.DataFrame(M, index=genes)
log(f"mean expression matrix {MEAN.shape}; nuclei per type " + json.dumps({t: int((ct == t).sum()) for t in TYPES}))
SPEC = MEAN.max(1) / MEAN.sum(1).replace(0, np.nan)
TOP = MEAN.idxmax(1)
MEAN.assign(top_type=TOP, specificity=SPEC, overall_mean=overall).to_csv(os.path.join(OUT, "all_genes_mean_expr_by_celltype.csv.gz"))

# ---- 1. map symbols --------------------------------------------------------------------------------------
mapping, sig_genes, sign = [], {}, {}
for s, d in SIGS.items():
    gl, sg = [], {}
    for direction in ("up", "down"):
        for g in d[direction]:
            hit = g if g in genes else next((a for a in ALIASES.get(g, []) if a in genes), None)
            mapping.append({"signature": s, "gene": g, "direction": direction, "mapped_to": hit or "", "found": hit is not None})
            if hit and hit not in gl:
                gl.append(hit); sg[hit] = -1.0 if direction == "down" else 1.0
    sig_genes[s], sign[s] = gl, sg
MAP = pd.DataFrame(mapping); MAP.to_csv(os.path.join(OUT, "signature_gene_mapping.csv"), index=False)
for s in SIGS:
    mm = MAP[MAP.signature == s]
    log(f"{s}: listed {len(mm)}, found {int(mm.found.sum())}; not found: {list(mm.loc[~mm.found, 'gene'])}; "
        f"renamed: {dict(zip(mm.loc[mm.found & (mm.gene != mm.mapped_to), 'gene'], mm.loc[mm.found & (mm.gene != mm.mapped_to), 'mapped_to']))}")

# ---- 2. localisation --------------------------------------------------------------------------------------
rows = []
for s, gl in sig_genes.items():
    for g in gl:
        r = {"signature": s, "gene": g, "direction": "down" if sign[s][g] < 0 else ("unsigned" if SIGS[s].get("unsigned") else "up"),
             "top_type": TOP[g], "specificity": SPEC[g], "overall_mean": overall[genes.get_loc(g)]}
        r.update({f"mean_{slug(t)}": MEAN.loc[g, t] for t in TYPES})
        rows.append(r)
LOC = pd.DataFrame(rows); LOC.round(4).to_csv(os.path.join(RES, "signature_localisation_genes.csv"), index=False)
comp = pd.crosstab(LOC.signature, LOC.top_type).reindex(columns=TYPES, fill_value=0).reindex(list(SIGS))
bg = TOP.value_counts().reindex(TYPES, fill_value=0)
compf = comp.div(comp.sum(1), axis=0)
comp_out = comp.copy(); comp_out.loc["All 29,191 genes (background)"] = bg
comp_out.to_csv(os.path.join(RES, "signature_source_composition.csv"))
log("source composition (counts):\n" + comp_out.to_string())
log("median specificity per signature: " + LOC.groupby("signature").specificity.median().round(3).to_dict().__repr__())

# chi-square with permutation p
obs_tab = comp.loc[:, comp.sum(0) > 0]
chi_obs = chi2_contingency(obs_tab)[0]
rng = np.random.default_rng(SEED)
lab, tops = LOC.signature.values.copy(), LOC.top_type.values
cnt_ge = 0
for _ in range(NNULL):
    tab = pd.crosstab(rng.permutation(lab), tops)
    tab = tab.loc[:, tab.sum(0) > 0]
    if chi2_contingency(tab)[0] >= chi_obs: cnt_ge += 1
chi_p_perm = (cnt_ge + 1) / (NNULL + 1)
chi_p_asym = chi2_contingency(obs_tab)[1]
jac = {}
for a in SIGS:
    for b in SIGS:
        A, B = set(sig_genes[a]), set(sig_genes[b]); jac[(a, b)] = len(A & B) / len(A | B)
JAC = pd.Series(jac).unstack(); JAC.round(4).to_csv(os.path.join(RES, "signature_jaccard.csv"))
shared = {f"{a}&{b}": sorted(set(sig_genes[a]) & set(sig_genes[b])) for i, a in enumerate(SIGS) for b in list(SIGS)[i + 1:]}
log(f"chi-square signature x source: chi2={chi_obs:.2f}, asymptotic p={chi_p_asym:.4g}, permutation p={chi_p_perm:.4g}")
log("Jaccard:\n" + JAC.round(3).to_string() + "\nshared genes: " + json.dumps(shared))

# ---- 3. random-gene null (decile matched) -------------------------------------------------------------------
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
        tt = top_idx[pick]
        null[i] = np.bincount(tt, minlength=len(TYPES)) / len(pick); null_cs[i] = np.isin(tt, CS).mean()
    r = {"signature": s, "n_genes": len(gl), "obs_frac_chol_or_stellate": obs_cs, "null_mean_chol_or_stellate": null_cs.mean(),
         "fold_vs_null": obs_cs / null_cs.mean() if null_cs.mean() > 0 else np.nan,
         "p_chol_or_stellate": (1 + (null_cs >= obs_cs).sum()) / (1 + NNULL)}
    for k, t in enumerate(TYPES):
        r[f"obs_frac_{slug(t)}"] = obs_frac[k]; r[f"null_mean_{slug(t)}"] = null[:, k].mean()
        r[f"p_{slug(t)}"] = (1 + (null[:, k] >= obs_frac[k]).sum()) / (1 + NNULL)
    null_rows.append(r)
NULL = pd.DataFrame(null_rows); NULL.round(5).to_csv(os.path.join(RES, "signature_localisation_null.csv"), index=False)
log("null test:\n" + NULL[["signature", "n_genes", "obs_frac_chol_or_stellate", "null_mean_chol_or_stellate", "fold_vs_null",
                          "p_chol_or_stellate", "p_Hepatocyte", "p_Cholangiocyte", "p_Stellate_Fibroblast"]].round(4).to_string())

# ---- figures: stacked bar + heatmap ---------------------------------------------------------------------------
bars = pd.concat([compf, (bg / bg.sum()).to_frame("All genes").T])
fig, ax = plt.subplots(figsize=(6.4, 3.4)); left = np.zeros(len(bars))
for t in TYPES:
    ax.barh(range(len(bars)), bars[t].values * 100, left=left, color=COLORS[t], label=t, edgecolor="white", lw=0.4)
    left += bars[t].values * 100
lbl = [f"{s} (n={len(sig_genes[s])})" for s in SIGS] + ["All 29,191 genes"]
ax.set_yticks(range(len(bars))); ax.set_yticklabels(lbl, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("% of signature genes by highest-expressing cell type"); ax.set_xlim(0, 100)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, frameon=False)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_signature_source_stacked.png"), dpi=300); plt.close(fig)

hm_rows, labels, seps = [], [], []
for s in SIGS:
    sub = LOC[LOC.signature == s].copy()
    sub["o"] = sub.top_type.map({t: i for i, t in enumerate(TYPES)}); sub = sub.sort_values(["o", "specificity"], ascending=[True, False])
    for g in sub.gene:
        v = MEAN.loc[g, TYPES].values; hm_rows.append((v - v.mean()) / (v.std() if v.std() > 0 else 1))
        labels.append(g + (" (down)" if sign[s].get(g, 1) < 0 else ""))
    seps.append(len(hm_rows))
H = np.array(hm_rows)
fig, ax = plt.subplots(figsize=(5.2, 0.105 * len(H) + 1.6))
im = ax.imshow(H, cmap="RdBu_r", vmin=-2.3, vmax=2.3, aspect="auto", interpolation="nearest")
for y_ in seps[:-1]: ax.axhline(y_ - 0.5, color="black", lw=1.2)
start = 0
for s, e in zip(SIGS, seps):
    ax.text(len(TYPES) - 0.4, (start + e) / 2, s, rotation=270, va="center", ha="left", fontsize=8); start = e
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=4.6)
ax.set_xticks(range(len(TYPES))); ax.set_xticklabels(TYPES, rotation=40, ha="right", fontsize=7)
cb = plt.colorbar(im, ax=ax, shrink=0.35, pad=0.12); cb.set_label("Row z-score (mean log-norm expr.)", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_signature_heatmap_by_celltype.png"), dpi=300); plt.close(fig)

# ---- 4. ambient-robust (native-gene) scoring ----------------------------------------------------------------
def load_pb(t, setname):
    c = pd.read_csv(os.path.join(PBD, f"pb_counts_{setname}_{slug(t)}.csv.gz"), index_col=0)
    m = pd.read_csv(os.path.join(PBD, f"pb_meta_{setname}_{slug(t)}.csv"), index_col=0)
    c.index = c.index.astype(str); m.index = m.index.astype(str)
    return c, m.loc[c.index]
def logcpm(c): return np.log2(c.div(c.sum(1), axis=0) * 1e6 + 1)
def score(L, gs, sg):
    gs = [g for g in gs if g in L.columns and L[g].std() > 0]
    if not gs: return None, 0
    Z = (L[gs] - L[gs].mean()) / L[gs].std()
    return (Z * pd.Series({g: sg[g] for g in gs})).mean(1), len(gs)
nat_rows = []
for s in SIGS:
    for t in PB_TYPES:
        c, m = load_pb(t, "staged"); L = logcpm(c)
        sc_all, n_all = score(L, sig_genes[s], sign[s])
        native = [g for g in sig_genes[s] if TOP[g] == t]
        sc_nat, n_nat = score(L, native, sign[s])
        r = {"signature": s, "cell_type": t, "patients": len(m), "n_genes_all": n_all, "n_native": n_nat,
             "native_genes": ";".join(native)}
        r["rho_all"], r["p_all"] = spearmanr(m.F_stage, sc_all) if sc_all is not None else (np.nan, np.nan)
        r["rho_native"], r["p_native"] = spearmanr(m.F_stage, sc_nat) if sc_nat is not None else (np.nan, np.nan)
        nat_rows.append(r)
NAT = pd.DataFrame(nat_rows)
for col in ("all", "native"):
    NAT[f"q_{col}"] = np.nan
    for s in SIGS:
        ix = (NAT.signature == s) & NAT[f"p_{col}"].notna()
        NAT.loc[ix, f"q_{col}"] = multipletests(NAT.loc[ix, f"p_{col}"], method="fdr_bh")[1]
NAT = NAT[["signature", "cell_type", "patients", "n_genes_all", "rho_all", "p_all", "q_all",
           "n_native", "rho_native", "p_native", "q_native", "native_genes"]]
NAT.round(4).to_csv(os.path.join(RES, "signature_native_vs_all_scoring.csv"), index=False)
log("native vs all-gene scoring:\n" + NAT.drop(columns="native_genes").round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
for ax, s in zip(axes, SIGS):
    d = NAT[NAT.signature == s].set_index("cell_type").reindex(PB_TYPES); y = np.arange(len(PB_TYPES))
    ax.barh(y - 0.2, d.rho_all, 0.4, color="#bbbbbb", label="all genes")
    ax.barh(y + 0.2, d.rho_native.fillna(0), 0.4, color=[COLORS[t] for t in PB_TYPES], label="native genes only")
    for yy, (rn, qn, nn) in enumerate(zip(d.rho_native, d.q_native, d.n_native)):
        ax.text(1.38, yy + 0.2, "no native genes" if nn == 0 else f"native n={nn}, q={qn:.2g}",
                va="center", ha="right", fontsize=6, color="#333333")
    ax.axvline(0, color="black", lw=0.6); ax.set_xlim(-0.6, 1.4); ax.set_xticks([-0.5, 0, 0.5]); ax.set_title(s, fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(PB_TYPES, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Spearman rho with F stage", fontsize=8)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(RES, "fig_signature_native_vs_all_rho.png"), dpi=300); plt.close(fig)

# ---- 5. hepatocyte-enriched DE filter -----------------------------------------------------------------------
de = pd.read_csv(os.path.join(PBD, "de_trend_F_Hepatocyte.csv"), index_col=0)
others = MEAN[[t for t in TYPES if t != "Hepatocyte"]].max(1)
enriched = (MEAN["Hepatocyte"] >= 2 * others) | (SPEC.where(TOP == "Hepatocyte", 0) >= 0.5)
sig = de[de.padj < 0.05].copy()
sig["hep_mean"] = MEAN.loc[sig.index, "Hepatocyte"]; sig["max_other_mean"] = others.loc[sig.index]
sig["max_other_type"] = MEAN.loc[sig.index, [t for t in TYPES if t != "Hepatocyte"]].idxmax(1)
sig["top_type"] = TOP.loc[sig.index]; sig["specificity"] = SPEC.loc[sig.index]
sig["hepatocyte_enriched"] = enriched.loc[sig.index]
sig.sort_values("padj").round(5).to_csv(os.path.join(RES, "hepatocyte_trend_DE_with_enrichment.csv"))
keep = sig[sig.hepatocyte_enriched].sort_values("padj")
log(f"hepatocyte trend DEGs FDR<0.05: {len(sig)}; hepatocyte-enriched: {len(keep)} "
    f"(up {int((keep.log2FoldChange > 0).sum())}, down {int((keep.log2FoldChange < 0).sum())}); "
    f"non-enriched top types: {sig.loc[~sig.hepatocyte_enriched, 'top_type'].value_counts().to_dict()}")
log("top hepatocyte-enriched: " + "; ".join(f"{g}({r.log2FoldChange:+.2f}/F, q={r.padj:.2g})" for g, r in keep.head(15).iterrows()))
if "CYP2C19" in de.index:
    r = de.loc["CYP2C19"]
    log(f"CYP2C19: log2FC/F={r.log2FoldChange:.3f}, q={r.padj:.3g}; hep mean {MEAN.loc['CYP2C19','Hepatocyte']:.3f}, "
        f"max other {others['CYP2C19']:.3f} ({MEAN.loc['CYP2C19', [t for t in TYPES if t != 'Hepatocyte']].idxmax()}), "
        f"specificity {SPEC['CYP2C19']:.2f}, enriched={bool(enriched['CYP2C19'])}")

# ---- 6. background figure: all-gene score across disease groups ---------------------------------------------
order = ["Healthy", "F0-1", "F2", "F3", "F4", "End-stage"]
def grp(r):
    if r.disease_status == "Healthy control": return "Healthy"
    if r.disease_status == "end stage": return "End-stage"
    return "F0-1" if r.F_stage <= 1 else f"F{int(r.F_stage)}"
grp_rows = []
fig, axes = plt.subplots(len(SIGS), len(PB_TYPES), figsize=(13, 6.2), sharex=True)
rng2 = np.random.default_rng(SEED)
for i, s in enumerate(SIGS):
    for j, t in enumerate(PB_TYPES):
        c, m = load_pb(t, "all"); L = logcpm(c); scv, _ = score(L, sig_genes[s], sign[s])
        g_ = m.apply(grp, axis=1); ax = axes[i, j]
        data = [scv[g_ == k].values for k in order]
        ax.boxplot([d if len(d) else [np.nan] for d in data], widths=0.55, showfliers=False, medianprops=dict(color="black"))
        for k, d in enumerate(data):
            ax.scatter(np.full(len(d), k + 1) + rng2.uniform(-0.15, 0.15, len(d)), d, s=6, color=COLORS[t], alpha=0.8, zorder=3)
            grp_rows.append({"signature": s, "cell_type": t, "group": order[k], "n": len(d),
                             "median_score": np.median(d) if len(d) else np.nan})
        if i == 0: ax.set_title(t, fontsize=8)
        if j == 0: ax.set_ylabel(f"{s}\nscore", fontsize=7)
        ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=45, fontsize=6); ax.tick_params(axis="y", labelsize=6)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_signature_score_by_group.png"), dpi=300); plt.close(fig)
pd.DataFrame(grp_rows).round(4).to_csv(os.path.join(RES, "signature_score_by_group_3sigs.csv"), index=False)
log(f"done; total {time.time()-T0:.0f}s; peak RSS {PEAK[0]/1e9:.2f} GB")
