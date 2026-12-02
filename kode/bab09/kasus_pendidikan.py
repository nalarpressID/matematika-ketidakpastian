import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from data_pendidikan import buat_data

df = buat_data()                                                         #<1>
print(df.groupby("les")[["ses", "jam", "nilai"]].mean().round(2))

S = "C(sekolah, Treatment('negeri'))"
rumus = {"M1": "nilai ~ les",
         "M2": f"nilai ~ les + ses + jam + {S}",                         #<2>
         "M3": f"nilai ~ les * ses + jam + {S}"}                         #<3>
model = {k: smf.ols(f, data=df).fit(cov_type="HC3") for k, f in rumus.items()}
tabel = pd.DataFrame({k: m.params for k, m in model.items()})
tabel.index = [i.replace(S, "sekolah") for i in tabel.index]
urut = ["Intercept", "les", "ses", "les:ses", "jam", "sekolah[T.swasta]", "sekolah[T.madrasah]"]
tabel = tabel.loc[urut]
tabel.loc["se(les)"] = [m.bse["les"] for m in model.values()]
tabel.loc["R^2"] = [m.rsquared for m in model.values()]
print("\n" + tabel.round(2).to_string(na_rep=""))

m3 = model["M3"]                                                         #<4>
for s in [-1, 0, 1]:
    print(f"efek les bila ses = {s:+d}: {m3.params['les'] + m3.params['les:ses'] * s:.2f}")

m2 = smf.ols(rumus["M2"], data=df).fit()                                 #<5>
X, nama = m2.model.exog, [n.replace(S, "sekolah") for n in m2.model.exog_names]
print("\nVIF:", ", ".join(f"{nama[i]} {variance_inflation_factor(X, i):.2f}"
                          for i in range(1, X.shape[1])))
