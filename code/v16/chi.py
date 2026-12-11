import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
L = pd.read_csv("results/signature_localisation_genes.csv")
comp = pd.crosstab(L.signature, L.top_type); obs = comp.loc[:, comp.sum(0) > 0]
chi_obs, p_asym = chi2_contingency(obs)[:2]
rng = np.random.default_rng(0); lab, tops = L.signature.values.copy(), L.top_type.values; ge = 0; B = 10000
for _ in range(B):
    t = pd.crosstab(rng.permutation(lab), tops); t = t.loc[:, t.sum(0) > 0]
    ge += chi2_contingency(t)[0] >= chi_obs
print(f"n_genes {len(L)} chi2 {chi_obs:.2f} asym p {p_asym:.3g} perm p {(ge+1)/(B+1):.4g} (b={ge})")
pd.DataFrame([dict(n_genes=len(L), chi2=chi_obs, p_asymptotic=p_asym, b=ge, B=B, p_perm=(ge+1)/(B+1))]).to_csv("results/v16/signature_chisq_permutation.csv", index=False)
