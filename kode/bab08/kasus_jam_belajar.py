import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from data_belajar import buat_data

df = buat_data()                                              # 200 mahasiswa  #<1>
m1 = smf.ols("nilai ~ jam", data=df).fit()                    #<2>
print(m1.summary2().tables[1].iloc[:, :4].round(3))
print(f"R^2 = {m1.rsquared:.3f}, s = {np.sqrt(m1.scale):.2f}, n = {int(m1.nobs)}")

bp = het_breuschpagan(m1.resid, m1.model.exog)                #<3>
print(f"\nBreusch-Pagan: statistik = {bp[0]:.2f}, p = {bp[1]:.4f}")
m1r = smf.ols("nilai ~ jam", data=df).fit(cov_type="HC3")    #<4>
print(f"se(jam) klasik = {m1.bse['jam']:.3f}, robust HC3 = {m1r.bse['jam']:.3f}")

m2 = smf.ols("nilai ~ jam + I(jam**2)", data=df).fit(cov_type="HC3")   #<5>
print(f"\nmodel kuadratik: koef jam^2 = {m2.params['I(jam ** 2)']:.4f} "
      f"(se {m2.bse['I(jam ** 2)']:.4f}), R^2 = {m2.rsquared:.3f}")
print(f"AIC linear = {m1.aic:.1f}, AIC kuadratik = {m2.aic:.1f}")

baru = df.iloc[:0].assign(jam=[5.0, 10.0, 20.0])               #<6>
pred = m1.get_prediction(baru).summary_frame(alpha=0.05)
print("\nprediksi model linear:")
print(pred[["mean", "mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"]]
      .set_index(baru.jam).round(1))
