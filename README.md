# masld-signature-cell-origin

Code and results for the paper:

**Two of Three Published MASLD Fibrosis Signatures Over-Represent Cholangiocyte and Stellate-Cell Genes: A Comparative Single-Nucleus and Machine Learning Analysis**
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

**Classifiers:** a random forest on the 83 signature genes reaches a patient-level AUC of 0.85 in hepatocytes, against 0.70 with 2,000 variable genes (family-wise permutation p = 0.020).

Full tables are in `results/`.

## Repository layout

```
code/                     numbered pipeline (01-16) and shared helpers (revision_common.py)
results/                  result tables from scripts 01-10
results/revision/         result tables from scripts 11-16 (weighted source, nulls, replication checks, classifiers)
results/paper_figures/    figures used in the paper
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

All random steps use seed 0.

## Data sources

- GSE202379: Gribben C. et al., Nature 630:166–173 (2024), doi:10.1038/s41586-024-07465-2
- GSE244832: Kim H. Y. et al., J. Hepatol. 82(5):882–897 (2025), doi:10.1016/j.jhep.2024.10.044
- GSE135251: Govaere O. et al., Sci. Transl. Med. 12:eaba4448 (2020), doi:10.1126/scitranslmed.aba4448
- Signature gene lists: Govaere 2020; Moylan C. A. et al., Hepatology 59:471–482 (2014); Pantano L. et al., Sci. Rep. 11:18045 (2021)
- HGNC complete set (gene symbol mapping): genenames.org

## License

Code: MIT (see `LICENSE`). Result tables and figures: CC BY 4.0. The datasets are licensed by their providers.
