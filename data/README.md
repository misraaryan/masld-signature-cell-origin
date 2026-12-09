# Data

All inputs are public. Large files are not stored in this repository.

| Dataset | Source | What to download | Default local path |
|---|---|---|---|
| GSE202379 (discovery snRNA-seq, 59 libraries) | GEO, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE202379 | `GSE202379_RAW.tar` (per-sample `*-raw_counts.csv.gz`) and `GSE202379_series_matrix.txt.gz` | `data/GSE202379/raw/` |
| GSE244832 (replication snRNA-seq, 18 livers) | GEO, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE244832 | supplementary count matrix and series matrix | `data/GSE244832/raw/` |
| GSE135251 (bulk RNA-seq, 216 biopsies) | GEO, https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135251 | `GSE135251_RAW.tar` and the series matrix | `data/GSE135251/` |
| HGNC complete set | https://www.genenames.org/download/archive/ | `hgnc_complete_set.txt` | `data/annotation/hgnc_complete_set.txt` |

Processed `.h5ad` files (several GB) are written to `data/GSE202379/processed/` and `data/GSE244832/processed/`. Override these locations with the environment variables `MASLD_PROC`, `GSE244832_PROC`, `GSE244832_ATLAS`, `GSE135251_DIR` and `HGNC_FILE`.
