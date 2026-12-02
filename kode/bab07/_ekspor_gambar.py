"""Bangkitkan berkas .dat untuk gambar Bab 7 (jalankan dari folder kode/bab07)."""
import pathlib, numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab07"; OUT.mkdir(parents=True, exist_ok=True)

def tulis_hist(nama, nilai, tepi, norm=False):
    h, _ = np.histogram(nilai, bins=tepi, density=norm)
    with open(OUT / nama, "w") as f:
        f.write("x y\n")
        for a, b in zip(tepi[:-1], h): f.write(f"{a:.4f} {b:.5f}\n")
        f.write(f"{tepi[-1]:.4f} 0\n")

# distribusi permutasi (identik dengan permutasi.py)
rng = np.random.default_rng(371)
lama = rng.normal(70, 10, 25).round(1); baru = rng.normal(74, 10, 25).round(1)
g = np.concatenate([lama, baru]); d = np.empty(20_000)
for r in range(20_000):
    a = rng.permutation(g); d[r] = a[25:].mean() - a[:25].mean()
tepi = np.arange(-12, 12.01, 0.5)
tulis_hist("permutasi.dat", d, tepi, norm=True)
h, _ = np.histogram(d, bins=tepi); h = h / (h.sum() * 0.5); h[(tepi[:-1] > -4.09) & (tepi[:-1] < 4.0)] = 0
np.savetxt(OUT / "permutasi-ekor.dat", np.c_[tepi, np.r_[h, 0]], fmt="%.5f", header="x y", comments="")
# sebaran p (identik dengan sebaran_p.py)
rng = np.random.default_rng(7)
p0 = stats.ttest_ind(rng.normal(0, 1, (20000, 25)), rng.normal(0, 1, (20000, 25)), axis=1).pvalue
a = rng.normal(0, 1, (20000, 25)); b = rng.normal(0.5, 1, (20000, 25))
p1 = stats.ttest_ind(b, a, axis=1).pvalue
tulis_hist("p-h0.dat", p0, np.linspace(0, 1, 21)); tulis_hist("p-h1.dat", p1, np.linspace(0, 1, 21))
# kurva daya
an = TTestIndPower(); n = np.arange(5, 401, 5)
np.savetxt(OUT / "daya.dat", np.c_[n, *[an.power(effect_size=e, nobs1=n, alpha=0.05) for e in (0.2, 0.4, 0.5, 0.8)]],
           fmt="%.4f", header="n d2 d4 d5 d8", comments="")
print("ok")
