import numpy as np
from scipy import stats
from data_rumahtangga import buat_data

x = buat_data()["pengeluaran_kap"].to_numpy()
print("kuantil 10/25/50/75/90 :", np.round(np.percentile(x, [10, 25, 50, 75, 90]), 3))
print(f"kemencengan (skewness) : {stats.skew(x):.2f}")        #<1>
print(f"kurtosis berlebih      : {stats.kurtosis(x):.2f}")
lx = np.log(x)                                                  #<2>
print(f"setelah log: skewness {stats.skew(lx):.2f}, kurtosis {stats.kurtosis(lx):.2f}")
print(f"proporsi di atas rerata: {np.mean(x > x.mean()):.3f}")  #<3>

# ECDF: proporsi data <= t, tanpa pilihan lebar kelas  #<4>
xs = np.sort(x)
ecdf = lambda t: np.searchsorted(xs, t, side="right") / len(xs)
for t in [1.0, 2.0, 3.0]:
    print(f"F_n({t:.0f} juta) = {ecdf(t):.3f}")
