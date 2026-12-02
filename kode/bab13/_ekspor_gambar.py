"""Bangkitkan berkas .dat untuk gambar Bab 13 (jalankan dari folder kode/bab13)."""
import pathlib, numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from mekanisme_hilang import bangkitkan, hilang
from data_transaksi import buat_data
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab13"; OUT.mkdir(parents=True, exist_ok=True)

# 1. tiga mekanisme pada satu sampel (300 titik agar tidak terlalu padat)
rng = np.random.default_rng(1300)
pend, y = bangkitkan(rng)
for mek in ["MCAR", "MAR", "MNAR"]:
    h = hilang(mek, pend, y, np.random.default_rng(1301))
    j = np.arange(300)
    x = pend[j] + np.random.default_rng(1302).uniform(-0.3, 0.3, 300)  # sedikit getaran
    np.savetxt(OUT / f"hilang-{mek.lower()}.dat", np.c_[x, np.log(y[j]), h[j].astype(int)],
               fmt="%.3f", header="x ly h", comments="")
    print(mek, h.mean())

# 2. pencilan: satu sampel dengan kontaminasi 15%
rng = np.random.default_rng(1310)
x = rng.uniform(0, 10, 100); y = 2 + 0.5 * x + rng.normal(0, 1, 100)
k = rng.random(100) < 0.30 * (x > 5); y[k] -= rng.uniform(8, 12, k.sum())
X = sm.add_constant(x)
b = {"ols": sm.OLS(y, X).fit().params,
     "huber": sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit().params,
     "tukey": sm.RLM(y, X, M=sm.robust.norms.TukeyBiweight()).fit().params}
np.savetxt(OUT / "huber-titik.dat", np.c_[x, y, k.astype(int)], fmt="%.3f", header="x y k", comments="")
g = np.array([0, 10])
np.savetxt(OUT / "huber-garis.dat", np.c_[g, *(b[m][0] + b[m][1] * g for m in b)], fmt="%.4f",
           header="x ols huber tukey", comments="")
u = np.linspace(-7, 7, 281)
psi_h = np.clip(u, -1.345, 1.345)
psi_t = np.where(np.abs(u) <= 4.685, u * (1 - (u / 4.685) ** 2) ** 2, 0)
np.savetxt(OUT / "psi.dat", np.c_[u, u, psi_h, psi_t], fmt="%.4f", header="u ols huber tukey", comments="")
print({m: v.round(3) for m, v in b.items()}, k.sum())

# 3. presisi dan recall terhadap ambang
latih, uji = buat_data(seed=133), buat_data(seed=134)
f = ["log_nominal", "malam", "baru", "jarak"]
p = LogisticRegression(max_iter=1000).fit(latih[f], latih["tipu"]).predict_proba(uji[f])[:, 1]
pr, rc, th = precision_recall_curve(uji["tipu"], p)
amb = np.linspace(0.01, 0.6, 60)
idx = np.searchsorted(th, amb)
np.savetxt(OUT / "pr.dat", np.c_[amb, pr[idx], rc[idx]], fmt="%.4f", header="t presisi recall", comments="")
print(pr[idx][:3], rc[idx][:3])
