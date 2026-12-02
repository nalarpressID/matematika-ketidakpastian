import numpy as np
from data_umkm import buat_data

x = buat_data()["laba"].to_numpy()            # laba bulanan 80 UMKM (juta Rp)  #<1>
print(f"n = {x.size}, rerata = {x.mean():.2f}, median = {np.median(x):.2f}")

rng = np.random.default_rng(66)
B = 10_000
idx = rng.integers(0, x.size, size=(B, x.size))  # B sampel ulang, dengan pengembalian  #<2>
med_boot = np.median(x[idx], axis=1)               # median setiap sampel ulang  #<3>

se_boot = med_boot.std(ddof=1)
lo, hi = np.percentile(med_boot, [2.5, 97.5])      # interval persentil  #<4>
print(f"galat baku bootstrap median = {se_boot:.3f}")
print(f"interval persentil 95%      = [{lo:.2f}, {hi:.2f}]")
print(f"banyak nilai median bootstrap yang berbeda: {np.unique(med_boot).size}")
