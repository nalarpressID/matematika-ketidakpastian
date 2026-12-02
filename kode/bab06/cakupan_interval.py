import numpy as np
from scipy import stats

mu, sigma, n = 30.0, 8.0, 15             # waktu tempuh (menit); mu kita ketahui  #<1>
rng = np.random.default_rng(6)
X = rng.normal(mu, sigma, size=(100, n))     # 100 peneliti, masing-masing satu sampel

xbar = X.mean(axis=1)
se = X.std(axis=1, ddof=1) / np.sqrt(n)
t = stats.t.ppf(0.975, df=n - 1)             # kuantil t, bukan 1,96  #<2>
bawah, atas = xbar - t * se, xbar + t * se
kena = (bawah <= mu) & (mu <= atas)
print(f"t_0.975 dengan {n - 1} derajat bebas = {t:.3f}")
print(f"interval yang memuat mu: {kena.sum()} dari 100")
print("contoh tiga interval pertama:")
for i in range(3):
    print(f"  [{bawah[i]:6.2f}, {atas[i]:6.2f}]  memuat mu? {kena[i]}")

print("\ncakupan dari 100.000 ulangan:")        #<3>
print(f"{'n':>4}{'pakai 1,96':>12}{'pakai t':>10}")
for m in [5, 10, 15, 30, 100]:
    Y = rng.normal(mu, sigma, size=(100_000, m))
    yb, s = Y.mean(axis=1), Y.std(axis=1, ddof=1) / np.sqrt(m)
    z_ok = np.mean(np.abs(yb - mu) <= 1.96 * s)
    t_ok = np.mean(np.abs(yb - mu) <= stats.t.ppf(0.975, m - 1) * s)
    print(f"{m:4d}{z_ok:12.3f}{t_ok:10.3f}")
