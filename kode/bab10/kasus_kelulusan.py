import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from data_kelulusan import buat_data

df = buat_data()
m = smf.glm("lulus ~ ipk1 + kerja + beasiswa + jarak", data=df,
            family=sm.families.Binomial()).fit()                              #<1>
ci = m.conf_int()
tabel = pd.DataFrame({"koef": m.params, "se": m.bse,
                      "rasio odds": np.exp(m.params),                          #<2>
                      "IK95% bawah": np.exp(ci[0]), "IK95% atas": np.exp(ci[1])})
print(tabel.drop("Intercept").round(3))

m0 = smf.glm("lulus ~ ipk1", data=df, family=sm.families.Binomial()).fit()  #<3>
lr = m0.deviance - m.deviance
print(f"\ndeviance nol = {m.null_deviance:.1f}, M0 (ipk1) = {m0.deviance:.1f}, M penuh = {m.deviance:.1f}")
print(f"uji rasio likelihood M penuh vs M0: chi2 = {lr:.1f}, df = 3, p = {stats.chi2.sf(lr, 3):.2e}")

profil = pd.DataFrame({"ipk1": [2.8, 2.8, 3.4], "kerja": [0, 1, 1],          #<4>
                       "beasiswa": [0, 0, 1], "jarak": [10, 10, 10]})
print("\npeluang lulus tepat waktu:")
print(profil.assign(peluang=m.predict(profil).round(3)).to_string(index=False))

ame = m.get_margeff(at="overall").summary_frame()                             #<5>
print("\nefek marginal rata-rata (poin peluang):")
print((ame[["dy/dx", "Std. Err."]] * 100).round(2))
