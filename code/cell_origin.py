"""cell_origin.py - which liver cell types does a gene list come from?

Uses the genome-wide reference built from two MASLD single-nucleus atlases (GSE202379 discovery, GSE244832
replication; reference/cell_origin_reference.csv.gz). For any gene list (for example a new bulk signature) it reports
per gene: the cell type with the highest mean expression (specificity) and the apportioned bulk share per cell type,
and for the whole list: the cholangiocyte-plus-stellate share by both measures compared with 10,000 random gene sets
matched gene-for-gene on the expression decile (null 1 of the paper), with a one-sided p-value.

Example:
    python cell_origin.py COL1A1 COL1A2 KRT19 EPCAM ALB
    python cell_origin.py --file my_signature.txt --out result.csv
    >>> from cell_origin import cell_origin; per_gene, summary = cell_origin(["COL1A1", "KRT19"])
"""
import os, sys, argparse
import numpy as np, pandas as pd

TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
CS = ["Cholangiocyte", "Stellate/Fibroblast"]
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference", "cell_origin_reference.csv.gz")


def load_reference(path=REF):
    return pd.read_csv(path, index_col=0)


def cell_origin(genes, ref=None, n_null=10000, seed=0, cohort="disc"):
    """Return (per_gene DataFrame, summary dict). Genes not in the atlas are listed in summary['missing']."""
    ref = load_reference() if ref is None else ref
    genes = list(dict.fromkeys(g.strip() for g in genes if g and g.strip()))
    found = [g for g in genes if g in ref.index]; missing = [g for g in genes if g not in ref.index]
    if not found:
        raise ValueError("none of the genes are in the reference")
    shcol = f"share_{cohort}_chol_stellate"
    per = ref.loc[found, ["top_type", "specificity", f"share_{cohort}_Hepatocyte", shcol]].copy()
    per["top_is_chol_stellate"] = per.top_type.isin(CS)
    cs_top = ref.top_type.isin(CS).values; cs_share = ref[shcol].fillna(0).values
    dec = pd.qcut(ref.overall_mean.rank(method="first"), 10, labels=False).values
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}
    gi = ref.index.get_indexer(found); cnt = pd.Series(dec[gi]).value_counts().to_dict()
    rng = np.random.default_rng(seed)
    null = np.stack([np.concatenate([rng.choice(by_dec[d], k, replace=False) for d, k in cnt.items()]) for _ in range(n_null)])
    obs_top, obs_share = cs_top[gi].mean(), cs_share[gi].mean()
    nt, ns = cs_top[null].mean(1), cs_share[null].mean(1)
    summary = dict(n_genes=len(found), missing=missing,
                   chol_stellate_by_specificity=obs_top, null_specificity=nt.mean(),
                   p_specificity=(1 + (nt >= obs_top).sum()) / (1 + n_null),
                   chol_stellate_apportioned=obs_share, null_apportioned=ns.mean(),
                   hepatocyte_apportioned=per[f"share_{cohort}_Hepatocyte"].mean(),
                   p_apportioned=(1 + (ns >= obs_share).sum()) / (1 + n_null),
                   top_type_counts=per.top_type.value_counts().to_dict())
    return per, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("genes", nargs="*"); ap.add_argument("--file"); ap.add_argument("--out")
    ap.add_argument("--cohort", default="disc", choices=["disc", "repl"]); ap.add_argument("--n-null", type=int, default=10000)
    a = ap.parse_args()
    gl = list(a.genes) + (open(a.file).read().split() if a.file else [])
    per, s = cell_origin(gl, n_null=a.n_null, cohort=a.cohort)
    pd.set_option("display.width", 200); print(per.round(3).to_string())
    for k, v in s.items(): print(f"{k}: {round(v, 4) if isinstance(v, float) else v}")
    if a.out: per.to_csv(a.out)
