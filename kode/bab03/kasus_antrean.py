import numpy as np
from scipy import stats

rng = np.random.default_rng(2026)
laju, kapasitas, jam = 12, 15, 5000          # pasien/jam, kapasitas layan/jam  #<1>

# kedatangan: waktu antar-kedatangan eksponensial (menit)  #<2>
antar = rng.exponential(60 / laju, size=laju * jam * 2)
waktu = np.cumsum(antar)
jumlah = np.bincount((waktu[waktu < 60 * jam] // 60).astype(int), minlength=jam)

pois = stats.poisson(laju)
print(f"rerata kedatangan/jam: {jumlah.mean():.2f}, varians: {jumlah.var():.2f}")  #<3>
print(" k   frekuensi relatif   Poisson pmf")
for k in [6, 9, 12, 15, 18]:
    print(f"{k:2d}   {np.mean(jumlah == k):17.4f}   {pois.pmf(k):11.4f}")
print(f"P(N > {kapasitas}) simulasi {np.mean(jumlah > kapasitas):.4f}, "
      f"Poisson {pois.sf(kapasitas):.4f}")                                     #<4>
for l in [13, 14]:
    print(f"bila laju naik ke {l}/jam: P(N > {kapasitas}) = {stats.poisson(l).sf(kapasitas):.4f}")
