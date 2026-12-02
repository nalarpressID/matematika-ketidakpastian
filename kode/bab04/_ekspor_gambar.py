"""Bangkitkan berkas .dat untuk gambar Bab 4 (jalankan dari folder kode/bab04)."""
import pathlib, numpy as np
from scipy import stats
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab04"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(8)
for n in [1, 5, 30]:
    r = rng.exponential(5.0, size=(50_000, n)).mean(axis=1)
    se = 5 / np.sqrt(n)
    tepi = np.linspace(max(0, 5 - 4.2 * se), 5 + 5.5 * se, 46)
    h, _ = np.histogram(r, bins=tepi, density=True)
    with open(OUT / f"clt-{n}.dat", "w") as f:
        f.write("x y\n")
        for a, b in zip(tepi[:-1], h): f.write(f"{a:.4f} {b:.5f}\n")
        f.write(f"{tepi[-1]:.4f} 0\n")
    g = np.linspace(tepi[0], tepi[-1], 200)
    np.savetxt(OUT / f"clt-normal-{n}.dat", np.c_[g, stats.norm(5, se).pdf(g)], fmt="%.5f", header="x y", comments="")
# rerata berjalan (sama dengan ekor_berat.py)
rng = np.random.default_rng(12); N = 100_000
c = rng.standard_cauchy(N); p = rng.pareto(1.5, N) + 1; z = rng.normal(0, 1, N)
idx = np.unique(np.logspace(0, 5, 400).astype(int))
cols = [np.cumsum(v)[idx - 1] / idx for v in (z, p - 3, c)]
np.savetxt(OUT / "berjalan.dat", np.c_[idx, *cols], fmt="%.5f", header="n normal pareto cauchy", comments="")
print("ok")
