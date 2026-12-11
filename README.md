# masld-signature-cell-origin

Code and results for the paper:

**Cell-Type Origin of Three Published MASLD Fibrosis Gene Signatures: Single-Nucleus Attribution with Replication and Bulk-Cohort Checks**
Aryan Misra and Yasha Hasija, Department of Biotechnology, Delhi Technological University (2026).

The study asks which liver cell types three published bulk-tissue MASLD fibrosis signatures come from: Govaere 2020 (25 genes), Moylan 2014 (62) and Pantano 2021 (26). It uses a public single-nucleus atlas of 97,963 nuclei from 47 individuals, 38 of them staged MASLD patients (GSE202379). Each gene is placed in two ways:

- **By specificity:** the cell type with the highest mean expression.
- **By abundance-weighted pseudobulk contribution:** the share of the gene's bulk signal that comes from each cell type.

Both measures are tested against two nulls: random genes matched on expression, and random fibrosis-associated genes from an independent bulk cohort of 216 biopsies (GSE135251). The analysis is repeated in a second snRNA-seq cohort of 18 livers (GSE244832). Further analyses check whether signature scores computed inside one cell type reflect that cell type, and benchmark six classifiers across six cell types under patient-grouped cross-validation.

## Main result

Each cell shows the cholangiocyte-plus-stellate share of the signature, with the expected share in brackets.

| Signature | Specificity, discovery | Specificity, replication | Weighted, discovery | Weighted, replication | Fold over fibrosis-gene null (spec./weighted) |
|---|---|---|---|---|---|
| Govaere 2020 | 80% (27%) | 88% (28%) | 32% (9%) | 35% (11%) | 2.4 / 2.4 |
| Moylan 2014 | 90% (26%) | 93% (26%) | 45% (9%) | 53% (11%) | 2.9 / 3.5 |
| Pantano 2021 | 29% (25%) | 21% (27%) | 11% (9%) | 15% (11%) | 1.0 / 0.9 |

**Govaere and Moylan** over-represent cholangiocyte and stellate genes (p < 0.001 in both cohorts); Pantano does not.
- **Moylan:** these two cell types are the largest source of the bulk signal (45% vs 35% from hepatocytes).
- **Govaere:** hepatocytes still supply about half of the bulk signal, because they are so abundant.

**Within-cell-type scores:** signature scores computed inside hepatocytes track fibrosis stage through genes that hepatocytes barely express.

**Classifiers:** in one patient-level comparison (38 staged patients, mild F0-2 vs advanced F3-4, logistic regression with nested cross-validation), the 82 Govaere and Moylan genes separate the groups well above chance (hepatocyte pseudobulk AUC 0.88, whole-biopsy pseudobulk 0.84; permutation p = 0.005; 0.85 and 0.82 after DecontX). The 2,000 most variable genes reach 0.77-0.81; the difference is not significant (paired bootstrap 95% CIs include 0). The earlier nucleus-level benchmark of six classifiers across six cell types is kept in `results/` as a supplementary analysis.

**Checks in bulk tissue (216 biopsies, GSE135251):** cell-type fractions were estimated by non-negative least squares against a single-nucleus reference that contains none of the signature genes. Cholangiocyte fraction rises with stage (Spearman rho 0.38). Adjusting for the cholangiocyte and stellate fractions only slightly weakens each signature's link with stage (Govaere rho 0.74 to 0.71; Moylan 0.55 to 0.45), so most of that link reflects changes inside these cells rather than their number alone. Across biopsies, most signature genes co-vary most strongly with cholangiocyte or stellate marker genes (Govaere 84%, Moylan 77%, Pantano 13%; random genes 24%), in agreement with the single-nucleus attribution (Fisher p = 1e-4).

**Ambient RNA:** after DecontX (a Python implementation of the published model, run per sample), the attribution is unchanged, and hepatocyte scores still track stage. On six libraries (11,382 nuclei) the Python contamination estimates match the original R package celda 1.26 (per-nucleus Spearman 0.98-1.00, median absolute difference at most 0.015; `results/v12/celda_vs_python_theta.csv`).

Full tables are in `results/` and `results/v12/`.

## Use it on your own gene list

`code/cell_origin.py` uses the genome-wide reference in `reference/cell_origin_reference.csv.gz` (29,191 genes; mean expression per cell type, top cell type, specificity, and apportioned bulk share per cell type in both cohorts). It reports where each gene comes from and tests the whole list against expression-matched random genes:

```
python code/cell_origin.py COL1A1 COL1A2 KRT19 EPCAM ALB
python code/cell_origin.py --file my_signature.txt --out my_signature_origin.csv
```

```python
from cell_origin import cell_origin
per_gene, summary = cell_origin(["COL1A1", "KRT19", "ALB"])
```

## Repository layout

```
code/                     numbered pipeline (01-20), shared helpers (revision_common.py), DecontX (decontx_py.py), cell_origin.py
results/                  result tables from scripts 01-10
results/revision/         result tables from scripts 11-16 (weighted source, nulls, replication checks, classifiers)
results/v12/              bulk deconvolution, bulk co-expression check, DecontX re-check, patient-level ML, per-gene table
results/v16/              bulk deconvolution sensitivity runs (marker number, weighting), DecontX re-check, NNLS marker list, signature x cell-type permutation test, Fig. 4 input
code/v16/                 scripts for results/v16 and for Figs. 3 and 4 of the current paper
results/v16/paper_figures/ Figs. 1-4 of the current paper (Fig. 1 as TikZ source; Fig. 2 from 15_fig_fixes.py; Figs. 3-4 from code/v16)
reference/                genome-wide cell-origin reference used by cell_origin.py
supplementary/            extra figures and tables (Figs S1-S2, Tables S1-S4); not cited in the current paper
results/paper_figures/    figures from earlier versions of the paper (current figures are in results/v16/paper_figures/)
data/README.md            where to download the public inputs
```

## Reproducing the analysis

The analysis uses Python 3.13 and runs on an 8 GB laptop: samples are loaded one at a time.

```
pip install -r requirements.txt
```

Download the public inputs as described in `data/README.md`. Set the environment variables `MASLD_PROC`, `GSE244832_PROC`, `GSE244832_ATLAS`, `GSE135251_DIR` and `HGNC_FILE` to your local folders; by default they point to `data/`. Then run the scripts in order from `code/` (each script's header gives its exact command line):

| Step | Script | Output |
|---|---|---|
| 1. Load counts, QC, doublet removal | `01_load_qc.py` | `qc_filtered.h5ad`, QC tables |
| 2. Normalise, HVG, Harmony, Leiden, annotation | `02_integrate_annotate.py`, `03_refine_annotation.py` | `atlas.h5ad`, `cluster_annotation_curated.csv` |
| 3. Cell-type composition vs fibrosis | `04_composition.py` | `composition_stats.csv` |
| 4. Classifier benchmark (6 models × 6 cell types) | `05_classifiers.py` | `classifier_results.csv` |
| 5. Pseudobulk differential expression | `06_pseudobulk.py` | `pseudobulk/`, `hepatocyte_trend_DE_with_enrichment.csv` |
| 6. Signature localisation and random-gene null | `07_signature_localisation.py`, `07b_localisation_robustness.py` | `signature_localisation_*.csv` |
| 7. Figures | `08_paper_figures.py` | `paper_figures/` |
| 8. Replication cohort GSE244832 | `09_replication_gse244832.py`, `09b`–`09d` | `replication_*.csv` |
| 9. Classifier label permutation | `10_classifier_permutation.py` | `classifier_permutation.csv` |
| 10. Abundance-weighted source | `11_abundance_weighted.py` | `revision/weighted_share_*.csv` |
| 11. Fibrosis-gene null (internal pseudobulk) | `12_fibrosis_null.py` | `revision/fibrosis_null.csv` |
| 12. Power-matched native scores, partial correlation, signature-gene classifiers | `13_ambient_power_and_maxperm.py` | `revision/ambient_power_matched.csv`, `revision/classifier_sig_*.csv` |
| 13. Replication with stellate downsampling | `14_replication_downsample.py` | `revision/replication_downsample.csv` |
| 14. Figure revisions | `15_fig_fixes.py` | `revision/Fig*_rev.pdf` |
| 15. External bulk null from GSE135251 | `16_external_bulk_null.py` | `revision/external_bulk_null.csv` |
| 16. Bulk deconvolution and co-expression check (GSE135251) | `17_bulk_deconvolution.py` | `v12/gse135251_*.csv` |
| 17. Re-load counts and label nuclei for DecontX | `18a_load_label.py`, `18a2_relabel.py` | `qc_labelled.h5ad` |
| 18. DecontX per sample | `decontx_py.py` | `dx_parts/` |
| 19. Raw vs DecontX summaries and re-check | `18c_stream_summaries.py`, `18d_decontx_recheck.py` | `v12/decontx_*.csv` |
| 20. Patient-level ML: signature genes vs variable genes | `19_patient_ml.py` | `v12/patient_ml_sig_vs_hvg.csv` |
| 21. Genome-wide cell-origin reference | `20_build_reference.py` | `reference/cell_origin_reference.csv.gz` |
| 22. Python DecontX vs R celda on six libraries | `21a_celda_export.py`, `21b_celda_decontx.R` | `v12/celda_vs_python_theta.csv` |
| 23. Bulk deconvolution sensitivity (marker number, weighting) and co-expression | `v16/run_script17_sensitivity.sh` | `v16/script17_sensitivity/` |
| 24. NNLS marker list and its overlap with the bulk data | `v16/markers.py`, `v16/inbulk.py` | `v16/nnls_markers_50.csv` |
| 25. Signature x cell-type chi-square with label permutation | `v16/chi.py` | `v16/signature_chisq_permutation.csv` |
| 26. DecontX re-check (re-run; log keeps the printed contamination figures) | `18d_decontx_recheck.py` | `v16/script18d_rerun/` |
| 27. Figs. 3 and 4 of the current paper | `v16/fig3.py`, `v16/fig4.py` | `v16/paper_figures/` |

All random steps use seed 0.

## Data sources

- GSE202379: Gribben C. et al., Nature 630:166–173 (2024), doi:10.1038/s41586-024-07465-2
- GSE244832: Kim H. Y. et al., J. Hepatol. 82(5):882–897 (2025), doi:10.1016/j.jhep.2024.10.044
- GSE135251: Govaere O. et al., Sci. Transl. Med. 12:eaba4448 (2020), doi:10.1126/scitranslmed.aba4448
- Signature gene lists: Govaere 2020; Moylan C. A. et al., Hepatology 59:471–482 (2014); Pantano L. et al., Sci. Rep. 11:18045 (2021)
- HGNC complete set (gene symbol mapping): genenames.org

## License

Code: MIT (see `LICENSE`). Result tables and figures: CC BY 4.0. The datasets are licensed by their providers.
