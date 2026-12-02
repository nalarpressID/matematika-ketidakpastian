"""Bangkitkan berkas .dat untuk gambar Bab 8 (jalankan dari folder kode/bab08)."""
import pathlib, numpy as np
import statsmodels.formula.api as smf
from data_belajar import buat_data
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab08"; OUT.mkdir(parents=True, exist_ok=True)
# Kode 8.1: titik, garis, residual
rng = np.random.default_rng(80); x = rng.uniform(2, 16, 30).round(1); y = 50 + 2.5 * x + rng.normal(0, 6, 30)
b1, b0 = np.polyfit(x, y, 1)
np.savetxt(OUT / "ols-titik.dat", np.c_[x, y, b0 + b1 * x], fmt="%.4f", header="x y yhat", comments="")
print("garis", b0, b1)
# Kode 8.2: sebaran b1
rng = np.random.default_rng(81); x = rng.uniform(2, 16, 30).round(1); Sxx = np.sum((x - x.mean())**2)
Y = 50 + 2.5 * x + rng.normal(0, 6, size=(10_000, 30))
b = ((x - x.mean()) * (Y - Y.mean(1, keepdims=True))).sum(1) / Sxx
tepi = np.arange(1.4, 3.61, 0.05); h, _ = np.histogram(b, bins=tepi, density=True)
with open(OUT / "sebaran-b1.dat", "w") as f:
    f.write("x y\n")
    for a, c in zip(tepi[:-1], h): f.write(f"{a:.3f} {c:.5f}\n")
    f.write(f"{tepi[-1]:.3f} 0\n")
print("se", 6 / np.sqrt(Sxx), h.max())
# studi kasus
df = buat_data()
m1 = smf.ols("nilai ~ jam", data=df).fit(); m2 = smf.ols("nilai ~ jam + I(jam**2)", data=df).fit()
df.assign(fit=m1.fittedvalues, res=m1.resid).to_csv(OUT / "kasus.dat", sep=" ", index=False, float_format="%.4f")
g = df.iloc[:0].assign(jam=np.linspace(0.5, 24, 95))
p = m1.get_prediction(g).summary_frame()
np.savetxt(OUT / "kasus-pita.dat", np.c_[g.jam, p["mean"], p.mean_ci_lower, p.mean_ci_upper, p.obs_ci_lower,
           p.obs_ci_upper, m2.predict(g)], fmt="%.4f", header="x m clo chi plo phi kuad", comments="")
print(df.nilai.min(), df.jam.max(), m1.resid.abs().max())
