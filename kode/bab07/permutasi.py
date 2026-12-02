import numpy as np
from scipy import stats

rng = np.random.default_rng(371)
lama = rng.normal(70, 10, size=25).round(1)       # nilai ujian, metode lama  #<1>
baru = rng.normal(74, 10, size=25).round(1)       # metode baru
d_obs = baru.mean() - lama.mean()
print(f"rerata lama = {lama.mean():.2f}, rerata baru = {baru.mean():.2f}, selisih = {d_obs:.2f}")

gabung = np.concatenate([lama, baru])          # di bawah H0 label tidak berarti  #<2>
R = 20_000
d_perm = np.empty(R)
for r in range(R):
    acak = rng.permutation(gabung)                # kocok label kelompok  #<3>
    d_perm[r] = acak[25:].mean() - acak[:25].mean()

p_perm = np.mean(np.abs(d_perm) >= abs(d_obs))    # dua arah  #<4>
print(f"p-value permutasi (dua arah) = {p_perm:.4f}")

t = stats.ttest_ind(baru, lama, equal_var=False)   # uji t Welch  #<5>
print(f"uji t Welch: t = {t.statistic:.3f}, df = {t.df:.1f}, p = {t.pvalue:.4f}")
