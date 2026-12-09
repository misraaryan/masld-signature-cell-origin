"""
11_abundance_weighted.py - revision step 1: abundance-weighted share of each signature gene's bulk signal.

For each donor p, raw counts are summed per broad cell type k (7 lineages + 'Other' = Cycling [+ Schwann/neural in
GSE244832]; all nuclei, no minimum) -> C_pk(g). The donor's 'bulk' CPM is sum_k C_pk(g) / L_p * 1e6 with L_p the
library over ALL nuclei, so the share of gene g's bulk signal contributed by type k is f_pk(g) = C_pk(g) / sum_k C_pk(g)
(this weights each type by its nuclei number x UMI per nucleus, i.e. by what an snRNA 'bulk' of that donor contains).
f_pk(g) is averaged over donors with sum_k C_pk(g) > 0; per signature we report the mean over genes of the share from
hepatocytes, cholangiocytes, stellate/fibroblasts, chol+stellate and all others, and the number of genes whose
majority (>50%) share comes from chol+stellate or from hepatocytes. Groups: all donors, staged (38), F0-2, F3-4,
healthy, end-stage (GSE202379); all, NORMAL, MASL, MASH (GSE244832).
Null: 10,000 random gene sets matched gene-for-gene on overall mean log-normalised expression decile (as 07/09b);
same statistic; fold = observed / null mean; one-sided permutation p (+1) for chol+stellate share >= observed and for
hepatocyte share <= observed. Donor bootstrap (2,000) 95% CI of the signature shares.
Sensitivity (fixed cell-type weights, since snRNA under-represents hepatocyte cytoplasmic mRNA): per donor, the
within-type CPM profile e_pk(g) (types with >= 10 nuclei) is re-weighted with w_hep = 0.70, chol and stellate at their atlas
nuclei proportions, the rest of the weight split over the other types by atlas proportions;
stress tests w_hep = 0.80 / 0.90 / 0.95 with all other types scaled proportionally to their atlas proportions; plus the
break-even hepatocyte weight at which the signature's hepatocyte share equals its chol+stellate share. Ambient
sensitivity (SoupX-style): a fraction rho = 0.05 / 0.10 / 0.20 of each type's UMIs is assumed to be ambient with the
donor's pooled profile and subtracted before computing the observed shares.
Outputs (results/revision/): weighted_share_summary.csv, weighted_share_genes.csv, weighted_share_sensitivity.csv,
weighted_breakeven.csv, weighted_umi_share_by_type.csv, Fig_weighted.pdf/.png; caches cache_pb_<cohort>.npz.
Usage: python -I 11_abundance_weighted.py <results_dir>
"""
import sys, os, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from revision_common import (TYPES, ALLT, CS, SEED, NNULL, SIGORDER, LAB, slug, map_signatures, load_cache,
                             decile_sampler, null_sets)

warnings.filterwarnings("ignore")
RES = sys.argv[1]; OUT = os.path.join(RES, "revision"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
iH, iC, iS = ALLT.index("Hepatocyte"), ALLT.index("Cholangiocyte"), ALLT.index("Stellate/Fibroblast")
CHUNK = 4000


def gene_fracs(C):
    """C: donors x types x genes (raw counts). Returns donor-averaged share per type (types x genes)."""
    tot = C.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, C / tot, np.nan)
    return np.nanmean(f, 0)


def weighted_fracs(C, LIB, nn, w_hep, atlas_prop, scheme="atlas_cs"):
    """Fixed-weight sensitivity: per donor, within-type CPM profiles re-weighted by fixed type weights.
    scheme 'atlas_cs': chol and stellate at their atlas nuclei proportions, the remainder split over the other
    non-hepatocyte types by atlas proportion (the requested 70% scenario); 'proportional': every non-hepatocyte
    type scaled proportionally to its atlas nuclei proportion."""
    w = atlas_prop.copy(); nonh = [k for k in range(len(ALLT)) if k != iH]
    if scheme == "atlas_cs":
        oth = [k for k in range(len(ALLT)) if k not in (iH, iC, iS)]
        w[iH] = w_hep; rem = 1 - w_hep - w[iC] - w[iS]
        w[oth] = atlas_prop[oth] / atlas_prop[oth].sum() * rem
    else:
        w[iH] = w_hep; w[nonh] = atlas_prop[nonh] / atlas_prop[nonh].sum() * (1 - w_hep)
    out = []
    for p in range(C.shape[0]):
        ok = nn[p] >= 10
        lib = LIB[p][:, None].copy(); lib[lib == 0] = 1
        e = C[p] / lib * 1e6
        ww = np.where(ok, w, 0); ww = ww / ww.sum()
        contrib = e * ww[:, None]; tot = contrib.sum(0, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(tot > 0, contrib / tot, np.nan))
    return np.nanmean(np.stack(out), 0), w


def ambient_correct(C, rho):
    """SoupX-style global correction: a fraction rho of every type's UMIs is assumed to be ambient RNA with the
    donor's pooled (bulk) profile; that expectation is subtracted and floored at 0."""
    LIBk = C.sum(2, keepdims=True); bulk = C.sum(1, keepdims=True); bulk = bulk / bulk.sum(2, keepdims=True)
    return np.maximum(C - rho * LIBk * bulk, 0)


def sig_stats(F, gi):
    f = F[:, gi]
    cs = f[iC] + f[iS]
    return {"n_genes": len(gi), "share_Hepatocyte": np.nanmean(f[iH]), "share_Cholangiocyte": np.nanmean(f[iC]),
            "share_Stellate": np.nanmean(f[iS]), "share_chol_stellate": np.nanmean(cs),
            "share_others": np.nanmean(1 - f[iH] - cs),
            "n_majority_chol_stellate": int((cs > 0.5).sum()), "n_majority_hepatocyte": int((f[iH] > 0.5).sum())}


summary, gene_rows, sens_rows, be_rows, umi_rows, fig_data = [], [], [], [], [], {}
for cohort in ("GSE202379", "GSE244832"):
    d = load_cache(RES, cohort); C, nn, genes, meta = d["C"], d["nn"], pd.Index(d["genes"]), d["meta"]
    log(f"{cohort}: pseudobulk {C.shape}, donors {len(meta)}; nuclei per type {dict(zip(ALLT, nn.sum(0).tolist()))}")
    sig_genes, _ = map_signatures(genes)
    dec, by_dec = decile_sampler(d["overall"])
    atlas_prop = nn.sum(0) / nn.sum(); LIB = C.sum(2)
    # observed UMI share per type = the implicit weights of the snRNA 'bulk'
    umi = C.sum(2); umi = umi / umi.sum(1, keepdims=True)
    for k, t in enumerate(ALLT):
        umi_rows.append({"cohort": cohort, "cell_type": t, "nuclei_share_atlas": atlas_prop[k],
                         "umi_share_mean_over_donors": umi[:, k].mean(), "umi_share_min": umi[:, k].min(),
                         "umi_share_max": umi[:, k].max()})
    if cohort == "GSE202379":
        groups = {"all donors": np.ones(len(meta), bool), "staged (F0-4)": meta.group.isin(["F0-2", "F3-4"]).values,
                  "F0-2": (meta.group == "F0-2").values, "F3-4": (meta.group == "F3-4").values,
                  "Healthy": (meta.group == "Healthy").values, "End-stage": (meta.group == "End-stage").values}
    else:
        groups = {"all donors": np.ones(len(meta), bool), "NORMAL": (meta.group == "NORMAL").values,
                  "MASL": (meta.group == "MASL").values, "MASH": (meta.group == "MASH").values}
    rng = np.random.default_rng(SEED)
    NS = {s: null_sets(np.array([genes.get_loc(g) for g in sig_genes[s]]), dec, by_dec, rng) for s in SIGORDER}
    for gname, gm in groups.items():
        F = np.concatenate([gene_fracs(C[gm][:, :, i:i + CHUNK]) for i in range(0, C.shape[2], CHUNK)], 1)
        fcs, fh = F[iC] + F[iS], F[iH]
        for s in SIGORDER:
            gi = np.array([genes.get_loc(g) for g in sig_genes[s]])
            r = {"cohort": cohort, "group": gname, "n_donors": int(gm.sum()), "signature": s}; r.update(sig_stats(F, gi))
            nidx = NS[s]
            ncs, nh = np.nanmean(fcs[nidx], 1), np.nanmean(fh[nidx], 1)
            nmaj_cs, nmaj_h = (fcs[nidx] > 0.5).sum(1), (fh[nidx] > 0.5).sum(1)
            r.update({"null_share_chol_stellate": ncs.mean(), "fold_chol_stellate": r["share_chol_stellate"] / ncs.mean(),
                      "p_chol_stellate_ge": (1 + (ncs >= r["share_chol_stellate"]).sum()) / (1 + NNULL),
                      "null_share_Hepatocyte": nh.mean(), "fold_Hepatocyte": r["share_Hepatocyte"] / nh.mean(),
                      "p_Hepatocyte_le": (1 + (nh <= r["share_Hepatocyte"]).sum()) / (1 + NNULL),
                      "null_n_majority_chol_stellate": nmaj_cs.mean(), "null_n_majority_hepatocyte": nmaj_h.mean(),
                      "p_n_majority_chol_stellate_ge": (1 + (nmaj_cs >= r["n_majority_chol_stellate"]).sum()) / (1 + NNULL),
                      "null_share_Cholangiocyte": np.nanmean(F[iC][nidx], 1).mean(),
                      "null_share_Stellate": np.nanmean(F[iS][nidx], 1).mean()})
            # donor bootstrap CI (signature genes only)
            if gm.sum() >= 4:
                Cg = C[gm][:, :, gi]; br = np.random.default_rng(SEED + 1); bcs, bh = [], []
                for _ in range(2000):
                    Fb = gene_fracs(Cg[br.integers(0, Cg.shape[0], Cg.shape[0])])
                    bcs.append(np.nanmean(Fb[iC] + Fb[iS])); bh.append(np.nanmean(Fb[iH]))
                r.update({"ci_chol_stellate_lo": np.percentile(bcs, 2.5), "ci_chol_stellate_hi": np.percentile(bcs, 97.5),
                          "ci_Hepatocyte_lo": np.percentile(bh, 2.5), "ci_Hepatocyte_hi": np.percentile(bh, 97.5)})
            summary.append(r)
            if gname == "all donors":
                for g, j in zip(sig_genes[s], gi):
                    gr = {"cohort": cohort, "signature": s, "gene": g}
                    gr.update({f"share_{slug(t)}": F[k, j] for k, t in enumerate(ALLT)}); gr["share_chol_stellate"] = fcs[j]
                    gene_rows.append(gr)
                fig_data[(cohort, s)] = {t: np.nanmean(F[k, gi]) for k, t in enumerate(ALLT)}
                fig_data[(cohort, s)]["p"] = r["p_chol_stellate_ge"]
                nullmix = {t: np.nanmean(F[k][nidx], 1).mean() for k, t in enumerate(ALLT)}
                fig_data[(cohort, "null_" + s)] = nullmix
        if gname == "all donors":
            # genome-wide reference (all genes)
            log(f"{cohort} all genes: mean share hep {np.nanmean(fh):.3f}, chol+stel {np.nanmean(fcs):.3f}")
            fig_data[(cohort, "allgenes")] = {t: np.nanmean(F[k]) for k, t in enumerate(ALLT)}
    # ---- fixed-weight sensitivity + break-even --------------------------------------------------------------
    def add_sens(Fw, label, w_hep, w):
        fcs, fh = Fw[iC] + Fw[iS], Fw[iH]
        for s in SIGORDER:
            gi = np.array([genes.get_loc(g) for g in sig_genes[s]])
            r = {"cohort": cohort, "scenario": label, "w_hepatocyte": w_hep, "w_cholangiocyte": w[iC] if w is not None else np.nan,
                 "w_stellate": w[iS] if w is not None else np.nan, "signature": s}
            r.update(sig_stats(Fw, gi)); nidx = NS[s]
            ncs, nh = np.nanmean(fcs[nidx], 1), np.nanmean(fh[nidx], 1)
            r.update({"null_share_chol_stellate": ncs.mean(), "fold_chol_stellate": r["share_chol_stellate"] / ncs.mean(),
                      "p_chol_stellate_ge": (1 + (ncs >= r["share_chol_stellate"]).sum()) / (1 + NNULL),
                      "null_share_Hepatocyte": nh.mean(), "p_Hepatocyte_le": (1 + (nh <= r["share_Hepatocyte"]).sum()) / (1 + NNULL)})
            sens_rows.append(r)
    for w_hep, scheme in ((0.70, "atlas_cs"), (0.80, "proportional"), (0.90, "proportional"), (0.95, "proportional")):
        Fw = np.concatenate([weighted_fracs(C[:, :, i:i + CHUNK], LIB, nn, w_hep, atlas_prop, scheme)[0] for i in range(0, C.shape[2], CHUNK)], 1)
        w = weighted_fracs(C[:, :, :5], LIB, nn, w_hep, atlas_prop, scheme)[1]
        add_sens(Fw, f"fixed weights ({scheme})", w_hep, w)
    for rho in (0.05, 0.10, 0.20):
        Fa = np.concatenate([gene_fracs(ambient_correct(C, rho)[:, :, i:i + CHUNK]) for i in range(0, C.shape[2], CHUNK)], 1)
        add_sens(Fa, f"observed weights, ambient-corrected rho={rho:.2f}", np.nan, None)
    for s in SIGORDER:
        gi = np.array([genes.get_loc(g) for g in sig_genes[s]]); be = np.nan
        for w_hep in np.round(np.arange(0.05, 0.995, 0.01), 2):
            Fw = weighted_fracs(C[:, :, gi], LIB, nn, w_hep, atlas_prop, "proportional")[0]
            if np.nanmean(Fw[iH]) >= np.nanmean(Fw[iC] + Fw[iS]):
                be = w_hep; break
        be_rows.append({"cohort": cohort, "signature": s, "breakeven_w_hepatocyte": be,
                        "note": "hepatocyte weight (others proportional to atlas) at which hepatocyte share >= chol+stellate share (grid 0.05-0.99); NaN = never",
                        "atlas_nuclei_share_hepatocyte": atlas_prop[iH], "mean_umi_share_hepatocyte": umi[:, iH].mean()})
    log(f"{cohort} done")

S = pd.DataFrame(summary); S.round(5).to_csv(os.path.join(OUT, "weighted_share_summary.csv"), index=False)
pd.DataFrame(gene_rows).round(4).to_csv(os.path.join(OUT, "weighted_share_genes.csv"), index=False)
SE = pd.DataFrame(sens_rows); SE.round(5).to_csv(os.path.join(OUT, "weighted_share_sensitivity.csv"), index=False)
BE = pd.DataFrame(be_rows); BE.to_csv(os.path.join(OUT, "weighted_breakeven.csv"), index=False)
U = pd.DataFrame(umi_rows); U.round(4).to_csv(os.path.join(OUT, "weighted_umi_share_by_type.csv"), index=False)
cols = ["cohort", "group", "n_donors", "signature", "n_genes", "share_Hepatocyte", "share_chol_stellate", "share_Cholangiocyte",
        "share_Stellate", "share_others", "n_majority_chol_stellate", "n_majority_hepatocyte", "null_share_chol_stellate",
        "fold_chol_stellate", "p_chol_stellate_ge", "null_share_Hepatocyte", "p_Hepatocyte_le"]
pd.set_option("display.width", 250)
log("SUMMARY\n" + S[cols].round(3).to_string())
log("CI (all donors)\n" + S[S.group == "all donors"][["cohort", "signature", "ci_chol_stellate_lo", "ci_chol_stellate_hi",
                                                       "ci_Hepatocyte_lo", "ci_Hepatocyte_hi"]].round(3).to_string())
log("UMI share by type\n" + U.round(3).to_string())
log("SENSITIVITY\n" + SE[["cohort", "w_hepatocyte", "w_cholangiocyte", "w_stellate", "signature", "share_Hepatocyte",
                          "share_chol_stellate", "n_majority_chol_stellate", "n_majority_hepatocyte", "fold_chol_stellate",
                          "p_chol_stellate_ge"]].round(3).to_string())
log("BREAK-EVEN\n" + BE.round(3).to_string())

# ---- figure: single column ----------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
COL = {"Hepatocyte": "#E69F00", "Cholangiocyte": "#56B4E9", "Stellate/Fibroblast": "#D55E00", "Endothelial": "#009E73",
       "Immune": "#0072B2", "Other": "#BBBBBB"}
SEG = ["Cholangiocyte", "Stellate/Fibroblast", "Hepatocyte", "Endothelial", "Immune", "Other"]
def seg(v):
    return {"Cholangiocyte": v["Cholangiocyte"], "Stellate/Fibroblast": v["Stellate/Fibroblast"], "Hepatocyte": v["Hepatocyte"],
            "Endothelial": v["Endothelial"], "Immune": v["T/NK"] + v["Kupffer/Macrophage"] + v["B/Plasma"], "Other": v["Other"]}
bars, labels, ann, ypos, y = [], [], [], [], 0.0
for cohort, cl in (("GSE202379", "GSE202379 (discovery)"), ("GSE244832", "GSE244832 (replication)")):
    for s in SIGORDER:
        v = fig_data[(cohort, s)]; b = seg(v); bars.append(b); ypos.append(y); y += 0.78
        labels.append(f"{LAB[s]}"); p = v["p"]
        ann.append(f"{(b['Cholangiocyte'] + b['Stellate/Fibroblast']) * 100:.0f}%" + (" ***" if p < 0.001 else " **" if p < 0.01 else " *" if p < 0.05 else " ns"))
    nm = pd.DataFrame([fig_data[(cohort, "null_" + s)] for s in SIGORDER]).mean().to_dict()
    b = seg(nm); bars.append(b); ypos.append(y); labels.append("Random genes (null)")
    ann.append(f"{(b['Cholangiocyte'] + b['Stellate/Fibroblast']) * 100:.0f}%"); y += 0.78
    fig_data[(cohort, "ytitle")] = ypos[-4] - 0.62; y += 0.55
B = pd.DataFrame(bars)[SEG] * 100
fig, ax = plt.subplots(figsize=(3.5, 3.0)); left = np.zeros(len(B))
for t in SEG:
    ax.barh(ypos, B[t].values, left=left, color=COL[t], edgecolor="white", lw=0.4, height=0.66,
            label={"Stellate/Fibroblast": "Stellate/Fib."}.get(t, t)); left += B[t].values
for yy, a_ in zip(ypos, ann): ax.text(101, yy, a_, va="center", ha="left", fontsize=7)
for cohort, cl in (("GSE202379", "GSE202379 (discovery, 47 donors)"), ("GSE244832", "GSE244832 (replication, 18 donors)")):
    ax.text(0, fig_data[(cohort, "ytitle")], cl, fontsize=7, fontweight="bold", va="center", ha="left")
ax.text(101, -0.62, "Chol.+Stel.", fontsize=7, ha="left", va="center", style="italic")
ax.set_yticks(ypos); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("Share of pseudo-bulk signal by cell type (%)")
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.17), frameon=False, handlelength=1, columnspacing=0.8)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"Fig_weighted.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
log("saved Fig_weighted; done")
