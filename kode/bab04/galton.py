import numpy as np
from scipy import stats

rng = np.random.default_rng(2026)
baris, bola = 12, 10_000
# setiap bola memantul ke kanan (1) atau kiri (0) di setiap baris pasak  #<1>
pantulan = rng.integers(0, 2, size=(bola, baris))
wadah = pantulan.sum(axis=1)                 # posisi akhir = banyaknya pantulan kanan

frek = np.bincount(wadah, minlength=baris + 1) / bola
binom = stats.binom(baris, 0.5).pmf(np.arange(baris + 1))          #<2>
normal = stats.norm(6, np.sqrt(3))                                   #<3>
aprox = normal.cdf(np.arange(baris + 1) + 0.5) - normal.cdf(np.arange(baris + 1) - 0.5)
print("wadah  simulasi  binomial  normal")
for k in range(baris + 1):
    print(f"{k:5d}  {frek[k]:8.4f}  {binom[k]:8.4f}  {aprox[k]:6.4f}")
