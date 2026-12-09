"""
03_refine_annotation.py - curated cluster labels for GSE202379 atlas (leiden_0.5).
Why: the automatic score-based rule in 02 mislabelled cluster 3 as "Cycling" (MKI67 0%) and
flagged a hepatocyte cluster as ambiguous because hepatocyte genes dominate the background.
Labels below are set from marker evidence checked in the atlas (percent of nuclei expressing):
  0  ALB 98%, low UMI (median 2,435 counts)            -> Hepatocyte (low-UMI)
  1  ALB 99%, HAL 75%, SDS 61%, HAMP 34%                -> Hepatocyte (periportal-like)
  2  ALB 99%, CYP2E1 90%, CYP1A2 35%, GLUL 30%          -> Hepatocyte (pericentral-like)
  3  ALB 98%, PLIN2 81%, SQSTM1 92%, SERPINE1 72%, MKI67 0%; 71% end-stage -> Hepatocyte (stressed)
  4  KRT7, BICC1, PKHD1, ANXA4                          -> Cholangiocyte
  5  STAB2 84%, CLEC4G 44%, DNASE1L3                    -> Endothelial (LSEC)
  6  PTPRC, CD247, IL7R, NKG7                           -> T/NK
  7  ALB 100%, 65% of nuclei from one sample (E-SITTB6) -> Hepatocyte (sample-specific; flagged)
  8  MKI67 30%, TOP2A 43%, EZH2                         -> Cycling
  9  CD163 60%, MARCO 42%                               -> Kupffer/Macrophage
  10 MS4A1 58%, BANK1, PAX5                             -> B cell
  11 DCN 61%, RELN 64%, PDGFRB 31%                      -> Stellate/Fibroblast
  12 JCHAIN 30%, TENT5C, TXNDC5                         -> Plasma cell
Outputs (results/): atlas.h5ad (updated obs), umap_celltype.png, umap_celltype_broad.png,
cluster_annotation_curated.csv, celltype_counts_per_patient.csv,
celltype_pct_overall_by_disease.csv, celltype_pct_mean_per_sample_by_disease.csv
Usage: python -I 03_refine_annotation.py <results_dir>
"""
import sys, os
import pandas as pd, scanpy as sc
import matplotlib
matplotlib.use("Agg")

RES = sys.argv[1]
PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
os.makedirs(PROC, exist_ok=True)
sc.settings.figdir = RES
sc.settings.set_figure_params(dpi=150, dpi_save=300, frameon=False)
KEY = "leiden_0.5"
FINE = {"0": "Hepatocyte (low-UMI)", "1": "Hepatocyte (periportal-like)",
        "2": "Hepatocyte (pericentral-like)", "3": "Hepatocyte (stressed PLIN2+/SQSTM1+)",
        "4": "Cholangiocyte", "5": "Endothelial (LSEC)", "6": "T/NK",
        "7": "Hepatocyte (sample-specific)", "8": "Cycling", "9": "Kupffer/Macrophage",
        "10": "B cell", "11": "Stellate/Fibroblast", "12": "Plasma cell"}
BROAD = {k: ("Hepatocyte" if v.startswith("Hepatocyte") else
             "Endothelial" if v.startswith("Endothelial") else
             "B/Plasma" if v in ("B cell", "Plasma cell") else v) for k, v in FINE.items()}

a = sc.read_h5ad(os.path.join(PROC, "atlas.h5ad"))
a.obs["cell_type_auto"] = a.obs["cell_type"].astype(str)
a.obs["cell_type"] = a.obs[KEY].astype(str).map(FINE).astype("category")
a.obs["cell_type_broad"] = a.obs[KEY].astype(str).map(BROAD).astype("category")
assert a.obs["cell_type"].notna().all()

auto = pd.read_csv(os.path.join(RES, "cluster_annotation.csv"), dtype={"cluster": str})
auto["curated_label"] = auto["cluster"].map(FINE); auto["broad_label"] = auto["cluster"].map(BROAD)
auto["top_sample_pct"] = auto["cluster"].map(
    lambda c: round(a.obs.loc[a.obs[KEY] == c, "sample"].value_counts(normalize=True).iloc[0] * 100, 1))
auto["end_stage_pct"] = auto["cluster"].map(
    lambda c: round((a.obs.loc[a.obs[KEY] == c, "disease_status"] == "end stage").mean() * 100, 1))
auto.to_csv(os.path.join(RES, "cluster_annotation_curated.csv"), index=False)
print(auto[["cluster", "n_nuclei", "label", "curated_label", "top_sample_pct", "end_stage_pct"]].to_string())

sc.pl.umap(a, color="cell_type", save="_celltype.png", show=False, legend_fontsize=7)
sc.pl.umap(a, color="cell_type_broad", save="_celltype_broad.png", show=False, legend_fontsize=8)

ob = a.obs
cnt = pd.crosstab([ob["patient_id"], ob["sample"], ob["disease_status"], ob["F_stage"].fillna(-1)], ob["cell_type_broad"])
cnt["total"] = cnt.sum(axis=1)
cnt.to_csv(os.path.join(RES, "celltype_counts_per_patient.csv"))  # F_stage -1 = not staged (control/end stage)
pct = pd.concat({"overall": ob["cell_type_broad"].value_counts(normalize=True) * 100,
                 **{d: g["cell_type_broad"].value_counts(normalize=True) * 100
                    for d, g in ob.groupby("disease_status", observed=True)}}, axis=1).round(2)
pct.to_csv(os.path.join(RES, "celltype_pct_overall_by_disease.csv"))
ps = pd.crosstab(ob["sample"], ob["cell_type_broad"], normalize="index") * 100
ps = ps.join(ob.groupby("sample", observed=True)["disease_status"].first())
mps = ps.groupby("disease_status").mean().round(2).T
mps.to_csv(os.path.join(RES, "celltype_pct_mean_per_sample_by_disease.csv"))
print("\nPooled % by disease:\n", pct.to_string()); print("\nMean per-sample % by disease:\n", mps.to_string())
a.write_h5ad(os.path.join(PROC, "atlas.h5ad"), compression="gzip")
print("saved")
