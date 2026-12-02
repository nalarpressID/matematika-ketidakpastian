"""Bangkitkan berkas .dat untuk gambar Bab 6 (jalankan dari folder kode/bab06)."""
import pathlib, numpy as np
from scipy import stats
from data_umkm import buat_data
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab06"; OUT.mkdir(parents=True, exist_ok=True)
# 100 interval (sama persis dengan cakupan_interval.py)
mu, sigma, n = 30.0, 8.0, 15
rng = np.random.default_rng(6); X = rng.normal(mu, sigma, size=(100, n))
xb = X.mean(1); se = X.std(1, ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
lo, hi = xb - t * se, xb + t * se; ok = (lo <= mu) & (mu <= hi)
for nama, m in [("interval-kena.dat", ok), ("interval-luput.dat", ~ok)]:
    i = np.arange(1, 101)[m]
    np.savetxt(OUT / nama, np.c_[i, xb[m], xb[m] - lo[m], hi[m] - xb[m]], fmt="%.4f",
               header="i xbar em ep", comments="")
# distribusi bootstrap median (sama dengan bootstrap_median.py)
x = buat_data()["laba"].to_numpy()
rng = np.random.default_rng(66); idx = rng.integers(0, x.size, size=(10_000, x.size))
mb = np.median(x[idx], axis=1)
tepi = np.arange(2.5, 6.11, 0.1); h, _ = np.histogram(mb, bins=tepi)
with open(OUT / "boot-median.dat", "w") as f:
    f.write("x y\n")
    for a, b in zip(tepi[:-1], h): f.write(f"{a:.2f} {b}\n")
    f.write(f"{tepi[-1]:.2f} 0\n")
print(np.percentile(mb, [2.5, 97.5]), np.median(x), h.max(), mb.min(), mb.max())
