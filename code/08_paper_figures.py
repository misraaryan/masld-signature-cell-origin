"""
08_paper_figures.py - rebuild the paper figures and tables from saved results (no re-analysis).
IEEE style: single column 3.5 in, double column 7.16 in; 8 pt Arial; 300 dpi PNG + PDF; no in-figure titles;
bold panel letters; one fixed colourblind-safe (Okabe-Ito based) colour per cell type in every figure.
Outputs: results/paper_figures/Fig2..Fig6 (.png, .pdf), TableII_signature_localisation.csv,
TableIII_best_classifier.csv
Usage: python -I 08_paper_figures.py <results_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
OUT = os.path.join(RES, "paper_figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
SC, DC = 3.5, 7.16
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
COL = {"Hepatocyte": "#E69F00", "Cholangiocyte": "#56B4E9", "Endothelial": "#009E73", "T/NK": "#CC79A7",
       "Kupffer/Macrophage": "#0072B2", "Stellate/Fibroblast": "#D55E00", "B/Plasma": "#7F7F7F", "Cycling": "#B8B8B8"}
SHORT = {"Kupffer/Macrophage": "Kupffer/Mac.", "Stellate/Fibroblast": "Stellate/Fib."}
SIGLAB = {"Govaere2020": "Govaere 2020", "Moylan2014": "Moylan 2014", "Pantano2021": "Pantano 2021"}
def slug(t): return t.replace("/", "_")
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("saved", name)
def letter(ax, s, x=-0.12, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""

# ===== Fig 2: UMAP + marker dot plot ======================================================================
A = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r")
obs = A.obs[["cell_type_broad"]].copy(); umap = np.asarray(A.obsm["X_umap"]); names = A.obs_names.copy()
A.file.close(); del A
ct = obs["cell_type_broad"].astype(str).values
MARK = [("Hepatocyte", ["ALB", "APOA1", "CYP2E1"]), ("Cholangiocyte", ["KRT7", "KRT19", "BICC1"]),
        ("Endothelial", ["PECAM1", "STAB2", "CLEC4G"]), ("T/NK", ["CD3E", "NKG7", "IL7R"]),
        ("Kupffer/Macrophage", ["CD163", "MARCO", "VSIG4"]), ("Stellate/Fibroblast", ["DCN", "COL1A1", "PDGFRB"]),
        ("B/Plasma", ["MS4A1", "JCHAIN"]), ("Cycling", ["MKI67", "TOP2A"])]
q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad"), backed="r")
assert (q.obs_names == names).all()
genes = [g for _, gs in MARK for g in gs]; gidx = [list(q.var_names).index(g) for g in genes]
X = q.X[:]  # loads sparse counts (~2 GB); only marker columns are kept below
lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
Xm = X[:, gidx].toarray() / lib[:, None] * 1e4; del X; q.file.close(); del q
Xm = np.log1p(Xm)
rows = TYPES + ["Cycling"]
mean = np.array([Xm[ct == r].mean(0) for r in rows]); frac = np.array([(Xm[ct == r] > 0).mean(0) for r in rows])
del Xm
scaled = (mean - mean.min(0)) / np.where(np.ptp(mean, 0) > 0, np.ptp(mean, 0), 1)

fig = plt.figure(figsize=(DC, 3.0))
ax = fig.add_axes([0.0, 0.02, 0.40, 0.92])
order = np.random.default_rng(0).permutation(len(ct))
ax.scatter(umap[order, 0], umap[order, 1], c=[COL[c] for c in ct[order]], s=0.15, lw=0, rasterized=True)
for t in rows:
    m = ct == t
    if m.sum() == 0: continue
    cx, cy = np.median(umap[m, 0]), np.median(umap[m, 1])
    ax.text(cx, cy, SHORT.get(t, t), fontsize=7, ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.text(0.0, 0.0, f"n = {len(ct):,} nuclei", transform=ax.transAxes, fontsize=7, va="bottom")
letter(ax, "a", x=-0.02, y=0.98)
ax2 = fig.add_axes([0.50, 0.30, 0.43, 0.62])
xs, ys = np.meshgrid(np.arange(len(genes)), np.arange(len(rows)))
sc_ = ax2.scatter(xs.ravel(), ys.ravel(), s=(frac.ravel() * 38) + 0.3, c=scaled.ravel(), cmap="Greys", vmin=0, vmax=1,
                  edgecolors="black", linewidths=0.2)
ax2.set_xticks(range(len(genes))); ax2.set_xticklabels(genes, rotation=90, fontsize=6, style="italic")
ax2.set_yticks(range(len(rows))); ax2.set_yticklabels([SHORT.get(r, r) for r in rows], fontsize=7)
for tl, r in zip(ax2.get_yticklabels(), rows): tl.set_color(COL[r] if r != "Cycling" else "black")
ax2.set_xlim(-0.6, len(genes) - 0.4); ax2.set_ylim(len(rows) - 0.5, -0.5)
x0 = 0
for t, gs in MARK:
    ax2.add_patch(plt.Rectangle((x0 - 0.45, rows.index(t) - 0.45), len(gs) - 0.1, 0.9, fill=False, ec=COL[t], lw=0.8))
    x0 += len(gs)
ax2.tick_params(length=2); letter(ax2, "b", x=-0.33, y=1.0)
cax = fig.add_axes([0.945, 0.55, 0.012, 0.30]); cb = plt.colorbar(sc_, cax=cax); cb.set_label("Scaled mean", fontsize=6)
cb.ax.tick_params(labelsize=6, length=2)
for i, f in enumerate([0.25, 0.5, 1.0]):
    ax2.scatter([], [], s=f * 38 + 0.3, c="white", edgecolors="black", linewidths=0.3, label=f"{int(f*100)}%")
ax2.legend(title="% expressing", title_fontsize=6, fontsize=6, frameon=False, loc="upper left",
           bbox_to_anchor=(1.07, 0.38), handletextpad=0.2, labelspacing=0.5)
save(fig, "Fig2_atlas_umap_dotplot")

# ===== Fig 3: signature source composition (headline) ======================================================
comp = pd.read_csv(os.path.join(RES, "signature_source_composition.csv"), index_col=0)
null = pd.read_csv(os.path.join(RES, "signature_localisation_null.csv")).set_index("signature")
sigs = ["Govaere2020", "Moylan2014", "Pantano2021"]
fr = comp.loc[sigs, TYPES].div(comp.loc[sigs, TYPES].sum(1), axis=0) * 100
nullmean = pd.Series({t: null[f"null_mean_{slug(t)}"].mean() * 100 for t in TYPES})
fr.loc["Random (expected)"] = nullmean / nullmean.sum() * 100
labels = [f"{SIGLAB[s]}\n(n = {int(comp.loc[s, TYPES].sum())})" for s in sigs] + ["Random gene sets\n(decile-matched)"]
fig, ax = plt.subplots(figsize=(SC, 2.15))
left = np.zeros(len(fr))
for t in TYPES:
    ax.barh(range(len(fr)), fr[t].values, left=left, color=COL[t], edgecolor="white", lw=0.4, height=0.68, label=SHORT.get(t, t))
    left += fr[t].values
for i, s in enumerate(sigs):
    cs = null.loc[s, "obs_frac_chol_or_stellate"] * 100; p = null.loc[s, "p_chol_or_stellate"]
    ptxt = "p < 0.001" if p <= 0.0001 + 1e-9 else f"p = {p:.2f}"
    ax.text(101, i, f"{cs:.0f}%\n{ptxt}", va="center", ha="left", fontsize=6.5)
cs_null = (nullmean["Cholangiocyte"] + nullmean["Stellate/Fibroblast"]) / nullmean.sum() * 100
ax.text(101, 3, f"{cs_null:.0f}%", va="center", ha="left", fontsize=6.5)
ax.text(101, -0.75, "Chol.+Stel.", fontsize=6, ha="left", va="center", style="italic")
ax.set_yticks(range(len(fr))); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Signature genes by highest-expressing cell type (%)")
clean(ax)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.22), frameon=False, fontsize=6, handlelength=1, columnspacing=0.8)
save(fig, "Fig3_signature_sources")

# ===== Fig 4: signature genes x cell types heatmap =========================================================
loc = pd.read_csv(os.path.join(RES, "signature_localisation_genes.csv"))
mcols = [f"mean_{slug(t)}" for t in TYPES]
blocks, ylab, seps = [], [], []
for s in sigs:
    d = loc[loc.signature == s].copy()
    d["o"] = d.top_type.map({t: i for i, t in enumerate(TYPES)}); d = d.sort_values(["o", "specificity"], ascending=[True, False])
    v = d[mcols].values; z = (v - v.mean(1, keepdims=True)) / np.where(v.std(1, keepdims=True) > 0, v.std(1, keepdims=True), 1)
    blocks.append(z); ylab += [g + ("\u2193" if dr == "down" else "") for g, dr in zip(d.gene, d.direction)]; seps.append(len(ylab))
H = np.vstack(blocks).T  # cell types x genes (landscape for double column)
fig, ax = plt.subplots(figsize=(DC, 2.25))
im = ax.imshow(H, cmap="RdBu_r", vmin=-2.3, vmax=2.3, aspect="auto", interpolation="nearest")
for x in seps[:-1]: ax.axvline(x - 0.5, color="black", lw=0.9)
start = 0
for s, e in zip(sigs, seps):
    ax.text((start + e - 1) / 2, -0.9, SIGLAB[s], ha="center", va="bottom", fontsize=7, fontweight="bold"); start = e
ax.set_xticks(range(len(ylab))); ax.set_xticklabels(ylab, rotation=90, fontsize=4.3, style="italic")
ax.set_yticks(range(len(TYPES))); ax.set_yticklabels([SHORT.get(t, t) for t in TYPES], fontsize=7)
for tl, t in zip(ax.get_yticklabels(), TYPES): tl.set_color(COL[t])
ax.tick_params(length=1.5, pad=1)
cb = plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label("Row-scaled mean expression (z)", fontsize=6); cb.ax.tick_params(labelsize=6)
save(fig, "Fig4_signature_heatmap")

# ===== Fig 5: all-gene vs native-gene rho ===================================================================
nat = pd.read_csv(os.path.join(RES, "signature_native_vs_all_scoring.csv"))
PBT = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast"]
fig, axes = plt.subplots(2, 1, figsize=(SC, 3.6), sharex=True)
for ax, s, lt in zip(axes, ["Govaere2020", "Moylan2014"], "ab"):
    d = nat[nat.signature == s].set_index("cell_type").reindex(PBT)
    for i, t in enumerate(PBT):
        r = d.loc[t]
        ax.scatter(r.rho_all, i, marker="o", s=22, facecolors="white", edgecolors="#555555", lw=0.8, zorder=3)
        ax.text(r.rho_all, i - 0.32, stars(r.q_all), ha="center", va="center", fontsize=7, color="#555555")
        if r.n_native > 0 and not np.isnan(r.rho_native):
            ax.annotate("", xy=(r.rho_native, i), xytext=(r.rho_all, i),
                        arrowprops=dict(arrowstyle="-|>", color=COL[t], lw=0.9, shrinkA=3, shrinkB=3, mutation_scale=7))
            ax.scatter(r.rho_native, i, marker="o", s=22, color=COL[t], zorder=4)
            ax.text(r.rho_native, i + 0.33, stars(r.q_native), ha="center", va="center", fontsize=7, color=COL[t])
            ax.text(0.98, i, f"n={int(r.n_native)}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, color="#444444")
        else:
            ax.text(0.98, i, "no native genes", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, color="#444444")
    ax.axvline(0, color="black", lw=0.5, ls=":")
    ax.set_yticks(range(len(PBT))); ax.set_yticklabels([SHORT.get(t, t) for t in PBT]); ax.set_ylim(len(PBT) - 0.4, -0.6)
    for tl, t in zip(ax.get_yticklabels(), PBT): tl.set_color(COL[t])
    ax.text(0.01, 1.01, SIGLAB[s], transform=ax.transAxes, fontsize=7, fontweight="bold", va="bottom")
    clean(ax); letter(ax, lt, x=-0.38, y=1.0)
axes[-1].set_xlabel("Spearman \u03c1 with fibrosis stage (F0\u2013F4, n = 24\u201338 patients)")
axes[-1].set_xlim(-0.35, 0.95)
h = [Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=4, label="All signature genes"),
     Line2D([], [], marker="o", ls="", color="#333333", ms=4, label="Native genes only")]
axes[0].legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=2, frameon=False, fontsize=6)
fig.text(0.99, 0.003, "BH q: * <0.05, ** <0.01, *** <0.001", ha="right", fontsize=5.5, color="#555555")
fig.tight_layout(h_pad=1.2)
save(fig, "Fig5_ambient_native_rho")

# ===== Fig 6: classifier AUC heatmap + CD diagram ============================================================
cr = pd.read_csv(os.path.join(RES, "classifier_results.csv"))
fr_ = json.load(open(os.path.join(RES, "classifier_friedman.json")))
nem = pd.read_csv(os.path.join(RES, "classifier_nemenyi.csv"), index_col=0)
MODELS = ["LogReg", "LinearSVC", "RandomForest", "XGBoost", "KNN", "MLP"]
CTS = [t for t in TYPES if t in set(cr.cell_type)]
M = cr.pivot(index="model", columns="cell_type", values="patient_auc").reindex(index=MODELS, columns=CTS)
fig = plt.figure(figsize=(DC, 2.3))
ax = fig.add_axes([0.09, 0.24, 0.40, 0.68])
im = ax.imshow(M.values, cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
best = np.isclose(M.values, M.values.max(0, keepdims=True), atol=1e-9)  # ties all bold
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(v - 0.5) > 0.22 else "black", fontweight="bold" if best[i, j] else "normal")
ax.set_xticks(range(len(CTS))); ax.set_xticklabels([SHORT.get(c, c) for c in CTS], rotation=30, ha="right")
for tl, t in zip(ax.get_xticklabels(), CTS): tl.set_color(COL[t])
ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS); ax.tick_params(length=1.5)
cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Patient-level AUC", fontsize=6); cb.ax.tick_params(labelsize=6)
letter(ax, "a", x=-0.24, y=1.01)
# CD diagram (Nemenyi, alpha 0.05): CD = q_alpha * sqrt(k(k+1)/(6N)), q_0.05 (k=6) = 2.850
ranks = pd.Series(fr_["mean_rank"]).reindex(MODELS); k, N = len(MODELS), int(fr_["n_blocks"])
CD = 2.850 * np.sqrt(k * (k + 1) / (6 * N))
ax2 = fig.add_axes([0.58, 0.10, 0.42, 0.80]); ax2.set_xlim(-1.3, k + 2.3); ax2.set_ylim(0, 1); ax2.axis("off")
ax2.plot([1, k], [0.80, 0.80], color="black", lw=0.7)
for r in range(1, k + 1):
    ax2.plot([r, r], [0.80, 0.83], color="black", lw=0.6); ax2.text(r, 0.86, str(r), ha="center", fontsize=6.5)
ax2.plot([1, 1 + CD], [0.97, 0.97], color="black", lw=1.0); ax2.plot([1, 1], [0.955, 0.985], color="black", lw=0.8)
ax2.plot([1 + CD, 1 + CD], [0.955, 0.985], color="black", lw=0.8); ax2.text(1 + CD / 2, 1.0, f"CD = {CD:.2f}", ha="center", fontsize=6)
srt = ranks.sort_values(); half = int(np.ceil(k / 2))
for idx, (m, r) in enumerate(srt.items()):
    if idx < half:
        y = 0.62 - idx * 0.15; ax2.plot([r, r], [0.80, y], color="black", lw=0.6); ax2.plot([r, 0.95], [y, y], color="black", lw=0.6)
        ax2.text(0.92, y, f"{m} ({r:.2f})", ha="right", va="center", fontsize=6.5)
    else:
        y = 0.62 - (k - 1 - idx) * 0.15; ax2.plot([r, r], [0.80, y], color="black", lw=0.6); ax2.plot([r, k + 0.05], [y, y], color="black", lw=0.6)
        ax2.text(k + 0.08, y, f"({r:.2f}) {m}", ha="left", va="center", fontsize=6.5)
# cliques: maximal groups with all pairwise rank differences < CD
vals = srt.values; cliques = []
for i in range(k):
    j = i
    while j + 1 < k and vals[j + 1] - vals[i] < CD: j += 1
    if j > i and not any(a <= i and j <= b for a, b in cliques): cliques.append((i, j))
for n_, (i, j) in enumerate(cliques):
    y = 0.74 - n_ * 0.035; ax2.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color="black", lw=1.8, solid_capstyle="butt")
ax2.text(0.5 * (1 + k), 0.03, f"Friedman \u03c7\u00b2 = {fr_['friedman_chi2']:.1f}, p = {fr_['friedman_p']:.3f}; N = {N} cell types",
         ha="center", fontsize=6)
letter(ax2, "b", x=0.0, y=1.01)
save(fig, "Fig6_classifier_benchmark")

# ===== Tables =================================================================================================
mp = pd.read_csv(os.path.join(RES, "signature_localisation", "signature_gene_mapping.csv"))
nat_all = nat.set_index(["signature", "cell_type"])
t2 = []
for s in sigs:
    m_ = mp[mp.signature == s]; c = comp.loc[s, TYPES]; nl = null.loc[s]
    row = {"Signature": SIGLAB[s], "Genes listed": len(m_), "Genes found": int(m_.found.sum())}
    row.update({f"Top: {SHORT.get(t, t)}": int(c[t]) for t in TYPES})
    row.update({"Chol.+Stel. (%)": round(nl.obs_frac_chol_or_stellate * 100, 1),
                "Expected (%)": round(nl.null_mean_chol_or_stellate * 100, 1),
                "Fold": round(nl.fold_vs_null, 2), "Null p": nl.p_chol_or_stellate,
                "Median specificity": round(loc[loc.signature == s].specificity.median(), 3),
                "Hepatocyte rho all genes (q)": f"{nat_all.loc[(s, 'Hepatocyte'), 'rho_all']:.2f} ({nat_all.loc[(s, 'Hepatocyte'), 'q_all']:.3f})"})
    t2.append(row)
pd.DataFrame(t2).to_csv(os.path.join(OUT, "TableII_signature_localisation.csv"), index=False)
t3 = []
for c_ in TYPES:
    d = cr[cr.cell_type == c_]
    if d.empty:
        t3.append({"Cell type": c_, "Patients": 4, "Best classifier": "not evaluated (<10 patients with >=20 nuclei)"}); continue
    b = d.loc[d.patient_auc.idxmax()]
    t3.append({"Cell type": c_, "Patients": int(b.n_patients), "Best classifier": b.model,
               "Patient AUC": round(b.patient_auc, 3), "95% CI": f"{b.auc_ci_low:.2f}-{b.auc_ci_high:.2f}",
               "Nucleus balanced acc. (mean +/- SD)": f"{b.nucleus_bal_acc:.3f} +/- {b.nucleus_bal_acc_sd:.3f}",
               "Nucleus macro-F1": round(b.nucleus_macro_f1, 3), "CI excludes 0.5": bool(b.auc_ci_low > 0.5)})
pd.DataFrame(t3).to_csv(os.path.join(OUT, "TableIII_best_classifier.csv"), index=False)
print(pd.DataFrame(t2).to_string()); print(pd.DataFrame(t3).to_string())
print(f"CD={CD:.3f}; cliques={[(list(srt.index[i:j+1])) for i, j in cliques]}")
