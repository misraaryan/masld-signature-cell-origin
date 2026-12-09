"""
revision_common.py - shared helpers for the revision scripts 11-15.
Signature lists and alias rules are copied verbatim from 07_signature_localisation.py.
Patient x cell-type raw-count pseudobulk (all genes, all nuclei, no nucleus threshold) is built once by
11_abundance_weighted.py and cached in results/revision/cache_*.npz for scripts 12-14.
"""
import os
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad

PROC = os.environ.get("MASLD_PROC", "data/GSE202379/processed")
REP_PROC = os.environ.get("GSE244832_PROC", "data/GSE244832/processed")
TYPES = ["Hepatocyte", "Cholangiocyte", "Endothelial", "T/NK", "Kupffer/Macrophage", "Stellate/Fibroblast", "B/Plasma"]
ALLT = TYPES + ["Other"]          # 'Other' = Cycling (+ Schwann/neural in GSE244832): kept in the bulk total
CS = ["Cholangiocyte", "Stellate/Fibroblast"]
SEED, NNULL = 0, 10000
SIGORDER = ["Govaere2020", "Moylan2014", "Pantano2021"]
LAB = {"Govaere2020": "Govaere 2020", "Moylan2014": "Moylan 2014", "Pantano2021": "Pantano 2021"}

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


def slug(t): return t.replace("/", "_")


def map_signatures(genes):
    sig_genes, sign = {}, {}
    for s, d in SIGS.items():
        gl, sg = [], {}
        for direction in ("up", "down"):
            for g in d[direction]:
                hit = g if g in genes else next((a for a in ALIASES.get(g, []) if a in genes), None)
                if hit and hit not in gl:
                    gl.append(hit); sg[hit] = -1.0 if direction == "down" else 1.0
        sig_genes[s], sign[s] = gl, sg
    return sig_genes, sign


def build_pseudobulk(cohort):
    """Raw-count pseudobulk per donor x ALLT, plus per-nucleus overall mean log-normalised expression per gene
    (for decile matching, as in 07/09b) and nuclei counts. Returns dict of arrays."""
    if cohort == "GSE202379":
        lab = ad.read_h5ad(os.path.join(PROC, "atlas.h5ad"), backed="r").obs[
            ["patient_id", "disease_status", "F_stage", "gender", "cell_type_broad"]].copy()
        q = ad.read_h5ad(os.path.join(PROC, "qc_filtered.h5ad")); donor_col = "patient_id"
    else:
        lab = ad.read_h5ad(os.path.join(REP_PROC, "gse244832_atlas.h5ad"), backed="r").obs[
            ["donor", "group", "cell_type_broad"]].copy()
        q = ad.read_h5ad(os.path.join(REP_PROC, "gse244832_qc_filtered.h5ad")); donor_col = "donor"
    assert (q.obs_names == lab.index).all()
    genes = np.array(q.var_names); X = q.X.tocsr().astype(np.float32); del q
    ct = lab["cell_type_broad"].astype(str).values
    ct = np.where(np.isin(ct, TYPES), ct, "Other")
    donors = pd.Index(pd.unique(lab[donor_col].astype(str)))
    d_ix = donors.get_indexer(lab[donor_col].astype(str)); t_ix = np.array([ALLT.index(c) for c in ct])
    key = d_ix * len(ALLT) + t_ix
    G = sp.csr_matrix((np.ones(len(key), np.float32), (key, np.arange(len(key)))), shape=(len(donors) * len(ALLT), len(key)))
    C = np.asarray((G @ X).todense()).reshape(len(donors), len(ALLT), -1)
    nn = np.bincount(key, minlength=len(donors) * len(ALLT)).reshape(len(donors), len(ALLT))
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    X.data = np.log1p(X.data * np.repeat((1e4 / lib).astype(np.float32), np.diff(X.indptr)))
    overall = np.asarray(X.mean(0)).ravel(); del X
    if cohort == "GSE202379":
        meta = lab.groupby("patient_id", observed=True)[["disease_status", "F_stage", "gender"]].first()
        meta.index = meta.index.astype(str); meta = meta.loc[donors]
        meta["group"] = np.where(meta.disease_status == "Healthy control", "Healthy",
                         np.where(meta.disease_status == "end stage", "End-stage",
                         np.where(meta.F_stage <= 2, "F0-2", "F3-4")))
    else:
        meta = lab.groupby("donor", observed=True)[["group"]].first(); meta.index = meta.index.astype(str)
        meta = meta.loc[donors]
    return dict(C=C, nn=nn, genes=genes, overall=overall, donors=np.array(donors), meta=meta)


def load_cache(res, cohort):
    fn = os.path.join(res, "revision", f"cache_pb_{cohort}.npz")
    if not os.path.exists(fn):
        d = build_pseudobulk(cohort)
        np.savez_compressed(fn, C=d["C"], nn=d["nn"], genes=d["genes"], overall=d["overall"], donors=d["donors"])
        d["meta"].to_csv(fn.replace(".npz", "_meta.csv"))
    z = np.load(fn, allow_pickle=True)
    meta = pd.read_csv(fn.replace(".npz", "_meta.csv"), index_col=0); meta.index = meta.index.astype(str)
    return dict(C=z["C"], nn=z["nn"], genes=z["genes"].astype(str), overall=z["overall"], donors=z["donors"].astype(str), meta=meta)


def decile_sampler(overall, seed=SEED):
    dec = pd.qcut(pd.Series(overall).rank(method="first"), 10, labels=False).values
    by_dec = {d: np.where(dec == d)[0] for d in range(10)}
    return dec, by_dec


def null_sets(gi, dec, by_dec, rng, n=NNULL):
    d_s = dec[gi]; cnt = {d: int((d_s == d).sum()) for d in range(10) if (d_s == d).any()}
    return np.stack([np.concatenate([rng.choice(by_dec[d], k, replace=False) for d, k in cnt.items()]) for _ in range(n)])
