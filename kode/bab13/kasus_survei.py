import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from data_survei import buat_data

df = buat_data()
print(df.isna().mean().round(3).to_string())                                #<1>
aneh = df["pendapatan"] > 1000                                              #<2>
print(f"\npendapatan > 1.000 juta: {aneh.sum()} baris, mis. {df.loc[aneh, 'pendapatan'].iloc[0]:,.0f}")
df.loc[aneh, "pendapatan"] /= 1e6                       # salah satuan: rupiah -> juta
hilang = df["pendapatan"].isna()
print("median pengeluaran, pendapatan terisi vs kosong:",
      f"{df.loc[~hilang, 'pengeluaran'].median():.2f} vs {df.loc[hilang, 'pengeluaran'].median():.2f} juta")  #<3>

rumus = "np.log(pendapatan) ~ pendidikan + usia + kota"


def gabung_rubin(q, u):                                                     #<4>
    q, u, M = np.asarray(q), np.asarray(u), len(q)
    W, B = u.mean(), q.var(ddof=1)
    T = W + (1 + 1 / M) * B
    df_ = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2
    h = stats.t.ppf(0.975, df_) * np.sqrt(T)
    return q.mean(), q.mean() - h, q.mean() + h


hasil = {}
cc = df.dropna()
fit = smf.ols(rumus, cc).fit()
se_m = cc["pendapatan"].std() / np.sqrt(len(cc))
hasil["kasus lengkap"] = ((cc["pendapatan"].mean(), cc["pendapatan"].mean() - 1.96 * se_m,
                          cc["pendapatan"].mean() + 1.96 * se_m),
                         (fit.params["pendidikan"], *fit.conf_int().loc["pendidikan"]))

Z = pd.DataFrame({"pendidikan": df["pendidikan"], "usia": df["usia"], "kota": df["kota"],
                  "log_pengeluaran": np.log(df["pengeluaran"]),       # variabel bantu
                  "log_pendapatan": np.log(df["pendapatan"])})
qm, um, qb, ub = [], [], [], []
for m in range(20):                                                         #<5>
    imp = IterativeImputer(sample_posterior=True, max_iter=20, random_state=m)
    d = pd.DataFrame(imp.fit_transform(Z), columns=Z.columns)
    d["pendapatan"] = np.exp(d["log_pendapatan"])
    f = smf.ols(rumus, d).fit()
    qm.append(d["pendapatan"].mean()); um.append(d["pendapatan"].var() / len(d))
    qb.append(f.params["pendidikan"]); ub.append(f.bse["pendidikan"] ** 2)
hasil["imputasi berganda"] = (gabung_rubin(qm, um), gabung_rubin(qb, ub))

L = buat_data(lengkap=True)                                                 #<6>
hasil["data lengkap (acuan)"] = ((L["pendapatan"].mean(), np.nan, np.nan),
                                 (smf.ols(rumus, L).fit().params["pendidikan"], np.nan, np.nan))
print(f"\n{'metode':<22}{'rerata pendapatan':>18}{'IK 95%':>17}{'koef. pendidikan':>18}{'IK 95%':>17}")
for k, ((m, a, b), (c, d_, e)) in hasil.items():
    ik1 = f"[{a:.2f}; {b:.2f}]" if not np.isnan(a) else ""
    ik2 = f"[{d_:.3f}; {e:.3f}]" if not np.isnan(d_) else ""
    print(f"{k:<22}{m:18.2f}{ik1:>17}{c:18.4f}{ik2:>17}")
