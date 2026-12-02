import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from data_kunjungan import buat_data

df = buat_data()                                        # 30 puskesmas x 60 hari  #<1>
print(f"n = {len(df)}, rerata = {df.kunjungan.mean():.2f}, varians = {df.kunjungan.var():.2f}")
rumus, offset = "kunjungan ~ senin + hujan + desa", np.log(df.penduduk / 1000)

pois = smf.glm(rumus, data=df, family=sm.families.Poisson(), offset=offset).fit()  #<2>
print(f"Poisson: dispersi (Pearson chi2 / df) = {pois.pearson_chi2 / pois.df_resid:.2f}")  #<3>

alpha = smf.negativebinomial(rumus, data=df, offset=offset).fit(disp=0).params["alpha"]  #<4>
print(f"binomial negatif: alpha (MLE) = {alpha:.3f}")
nb = smf.glm(rumus, data=df, family=sm.families.NegativeBinomial(alpha=alpha),
             offset=offset).fit()

print(f"\n{'':10}{'Poisson':>9}{'se':>7}{'NB':>9}{'se':>7}{'rasio laju':>12}")   #<5>
for k in pois.params.index:
    print(f"{k:<10}{pois.params[k]:9.3f}{pois.bse[k]:7.3f}"
          f"{nb.params[k]:9.3f}{nb.bse[k]:7.3f}"
          f"{np.exp(nb.params[k]):12.3f}")
print(f"AIC Poisson = {pois.aic:.0f}, AIC binomial negatif = {nb.aic:.0f}")
