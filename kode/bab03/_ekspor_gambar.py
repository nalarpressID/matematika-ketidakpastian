"""Bangkitkan berkas .dat untuk gambar Bab 3 (jalankan dari folder kode/bab03)."""
import pathlib, numpy as np
from scipy import stats
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab03"; OUT.mkdir(parents=True, exist_ok=True)
k = np.arange(0, 21)
np.savetxt(OUT / "binom.dat", np.c_[k, stats.binom(20, 0.3).pmf(k)], fmt="%.5f", header="k p", comments="")
k = np.arange(0, 15)
np.savetxt(OUT / "poisson.dat", np.c_[k, stats.poisson(4).pmf(k)], fmt="%.5f", header="k p", comments="")
t = np.linspace(140, 190, 201)
np.savetxt(OUT / "normal.dat", np.c_[t, stats.norm(165, 7).pdf(t)], fmt="%.5f", header="x f", comments="")
t = np.linspace(0, 1.5, 151)
np.savetxt(OUT / "expon.dat", np.c_[t, stats.expon(scale=0.25).pdf(t)], fmt="%.5f", header="x f", comments="")
# antrean: sama persis dengan kasus_antrean.py
rng = np.random.default_rng(2026); laju, jam = 12, 5000
w = np.cumsum(rng.exponential(60 / laju, size=laju * jam * 2))
jumlah = np.bincount((w[w < 60 * jam] // 60).astype(int), minlength=jam)
k = np.arange(0, 27)
np.savetxt(OUT / "antrean.dat", np.c_[k, [np.mean(jumlah == i) for i in k], stats.poisson(laju).pmf(k)],
           fmt="%.5f", header="k sim pmf", comments="")
print("ok")
