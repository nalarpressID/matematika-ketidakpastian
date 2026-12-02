"""Bangkitkan berkas .dat untuk gambar Bab 1 (jalankan dari akar proyek)."""
import pathlib, numpy as np
AKAR = pathlib.Path(__file__).resolve().parents[2]
OUT = AKAR / "gambar/bab01"; OUT.mkdir(parents=True, exist_ok=True)

# Gambar 1.2: histogram selisih rerata dua kelas (sama persis dengan dgp_nilai.py)
rng = np.random.default_rng(2026)
def kelas(n=30):
    return rng.normal(70, 8, n) + rng.normal(0, 6, n)
a, b = kelas(), kelas()
selisih = np.array([kelas().mean() - kelas().mean() for _ in range(10_000)])
tepi = np.arange(-10, 10.01, 0.5)
h, _ = np.histogram(selisih, bins=tepi, density=True)
with open(OUT / "selisih-hist.dat", "w") as f:
    f.write("x y\n")
    for x, y in zip(tepi[:-1], h): f.write(f"{x:.2f} {y:.5f}\n")
    f.write(f"{tepi[-1]:.2f} 0\n")
sd = np.sqrt(2 * (8**2 + 6**2) / 30)
with open(OUT / "selisih-normal.dat", "w") as f:
    f.write("x y\n")
    for x in np.linspace(-10, 10, 201):
        f.write(f"{x:.2f} {np.exp(-x**2/(2*sd**2))/(sd*np.sqrt(2*np.pi)):.5f}\n")

# Gambar 1.3: taksiran rerata vs ukuran sampel, acak vs survei daring
rng = np.random.default_rng(5)
N = 200_000
pop = rng.lognormal(1.3, 0.55, N)
ikut = rng.random(N) < 1 / (1 + np.exp(-(np.log(pop) - 1.6) * 2.5))
with open(OUT / "bias-n.dat", "w") as f:
    f.write("n acak daring\n")
    for n in np.unique(np.logspace(1, np.log10(50_000), 40).astype(int)):
        f.write(f"{n} {rng.choice(pop, n, replace=False).mean():.4f} "
                f"{rng.choice(pop[ikut], n, replace=False).mean():.4f}\n")
print(f"mu = {pop.mean():.3f}; sd selisih teoretis = {sd:.3f}")
