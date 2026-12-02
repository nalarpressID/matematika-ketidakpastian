import numpy as np

rng = np.random.default_rng(5)
N = 200_000
pengeluaran = rng.lognormal(1.3, 0.55, N)  # populasi sejenis dengan Kode 1.2
mu = pengeluaran.mean()

# peluang ikut survei daring naik dengan pengeluaran  #<1>
p_ikut = 1 / (1 + np.exp(-(np.log(pengeluaran) - 1.6) * 2.5))
ikut = rng.random(N) < p_ikut
print(f"rerata populasi = {mu:.3f}; yang ikut survei daring: {ikut.sum():,} orang")

print("     n   acak sederhana   survei daring")
for n in [100, 1_000, 10_000, 50_000]:
    acak = rng.choice(pengeluaran, n, replace=False).mean()           #<2>
    daring = rng.choice(pengeluaran[ikut], n, replace=False).mean()   #<3>
    print(f"{n:6d}   {acak:14.3f}   {daring:13.3f}")
