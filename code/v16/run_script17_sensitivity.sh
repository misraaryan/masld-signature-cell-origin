#!/bin/sh
# Sensitivity runs of code/17_bulk_deconvolution.py (marker number and weighting), plus the co-expression run.
# Run from the repository root. Inputs: MASLD_RESULTS (snRNA results cache), GSE135251_DIR (bulk counts), HGNC table.
RES=${MASLD_RESULTS:-data/results}; BULK=${GSE135251_DIR:-data/GSE135251}; HGNC=data/annotation/hgnc_complete_set.txt
OUT=results/v16/script17_sensitivity
for s in "50 1" "25 1" "100 1" "50 0"; do set -- $s
  NMARK=$1 WEIGHT=$2 python -W ignore code/17_bulk_deconvolution.py "$RES" "$BULK" "$HGNC" $OUT/out_m$1_w$2 > $OUT/log_m$1_w$2.txt 2>&1
done
NMARK=25 WEIGHT=1 SUPP=results/signature_localisation_genes.csv python -W ignore code/17_bulk_deconvolution.py "$RES" "$BULK" "$HGNC" $OUT/out_coexpr > $OUT/log_coexpr.txt 2>&1
