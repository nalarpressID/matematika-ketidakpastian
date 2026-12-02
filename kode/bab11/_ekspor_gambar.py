"""Bangkitkan berkas .dat untuk gambar Bab 11 (jalankan dari folder kode/bab11)."""
import pathlib, numpy as np
from scipy import stats
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab11"; OUT.mkdir(parents=True, exist_ok=True)
t = np.linspace(0, 1, 401)
lik = stats.binom.pmf(9, 10, t); lik = lik / (lik.sum() * (t[1] - t[0]))  # dinormalisasi agar sebanding
np.savetxt(OUT / "ulasan.dat", np.c_[t, np.ones_like(t), stats.beta.pdf(t, 10, 2), stats.beta.pdf(t, 14, 6),
           stats.beta.pdf(t, 23, 7), lik], fmt="%.4f", header="t pu postu pp postp lik", comments="")
# jejak Metropolis (identik dengan konvergensi.py)
rng = np.random.default_rng(24); x = rng.poisson(7.3, size=24)
lp = lambda u: x.sum() * u - x.size * np.exp(u) - 0.5 * ((u - np.log(6)) / 0.5) ** 2
def met(n, s, a, rng):
    r, c, l = np.empty(n), a, lp(a)
    for i in range(n):
        u = c + rng.normal(0, s); lu = lp(u)
        if np.log(rng.random()) < lu - l: c, l = u, lu
        r[i] = c
    return np.exp(r)
rng = np.random.default_rng(112)
tr = [met(5000, s, np.log(2.0), rng) for s in (0.005, 0.15, 3.0)]
np.savetxt(OUT / "jejak.dat", np.c_[np.arange(1, 1501), *[r[:1500] for r in tr]], fmt="%.4f",
           header="i kecil wajar besar", comments="")
# A/B
rng = np.random.default_rng(1111)
tA = stats.beta(97, 1105).rvs(200_000, random_state=rng); tB = stats.beta(119, 1063).rvs(200_000, random_state=rng)
lift = tB / tA - 1; tepi = np.arange(-0.3, 1.01, 0.025); h, _ = np.histogram(lift, tepi, density=True)
with open(OUT / "ab-lift.dat", "w") as f:
    f.write("x y\n"); [f.write(f"{a:.4f} {b:.5f}\n") for a, b in zip(tepi[:-1], h)]; f.write(f"{tepi[-1]:.4f} 0\n")
h2 = h.copy(); h2[tepi[:-1] < 0] = 0
with open(OUT / "ab-lift-pos.dat", "w") as f:
    f.write("x y\n"); [f.write(f"{a:.4f} {b:.5f}\n") for a, b in zip(tepi[:-1], h2)]; f.write(f"{tepi[-1]:.4f} 0\n")
print(h.max(), lik.max(), stats.beta.pdf(t, 10, 2).max(), stats.beta.pdf(t, 23, 7).max())
