"""Bangkitkan berkas .dat untuk gambar Bab 5 (jalankan dari folder kode/bab05)."""
import pathlib, numpy as np
from scipy import stats
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab05"; OUT.mkdir(parents=True, exist_ok=True)
mu, s2n = 2.0, 36 / 10
c = np.linspace(0, 1.1, 111)
np.savetxt(OUT / "mse.dat", np.c_[c, ((1 - c) * mu) ** 2, c**2 * s2n, ((1 - c) * mu) ** 2 + c**2 * s2n],
           fmt="%.4f", header="c bias2 var mse", comments="")
rng = np.random.default_rng(24); x = rng.poisson(7.3, size=24)
g = np.linspace(4.5, 10.5, 301)
ll = np.array([stats.poisson(l).logpmf(x).sum() for l in g])
np.savetxt(OUT / "loglik.dat", np.c_[g, ll - ll.max()], fmt="%.4f", header="lam ll", comments="")
rng = np.random.default_rng(31); y = rng.gamma(2.5, 1.6, 150)
tepi = np.arange(0, 17, 1.0); h, _ = np.histogram(y, bins=tepi, density=True)
with open(OUT / "rawat-hist.dat", "w") as f:
    f.write("x y\n")
    for a, b in zip(tepi[:-1], h): f.write(f"{a:.2f} {b:.5f}\n")
    f.write(f"{tepi[-1]:.2f} 0\n")
t = np.linspace(0.01, 16, 300)
cols = [d.pdf(t, *d.fit(y, floc=0)) for d in (stats.expon, stats.gamma, stats.lognorm)]
np.savetxt(OUT / "rawat-pdf.dat", np.c_[t, *cols], fmt="%.5f", header="x eksp gamma lognorm", comments="")
print("ok")
