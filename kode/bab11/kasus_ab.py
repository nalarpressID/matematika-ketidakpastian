import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

n_A, k_A = 1200, 96                                # halaman lama: 8,0% konversi  #<1>
n_B, k_B = 1180, 118                                # halaman baru: 10,0% konversi
post_A = stats.beta(1 + k_A, 1 + n_A - k_A)         # prior Beta(1, 1)  #<2>
post_B = stats.beta(1 + k_B, 1 + n_B - k_B)

rng = np.random.default_rng(1111)
S = 200_000
tA = post_A.rvs(S, random_state=rng)                # sampel posterior  #<3>
tB = post_B.rvs(S, random_state=rng)
lift = tB / tA - 1
print(f"konversi A: {k_A / n_A:.2%}, B: {k_B / n_B:.2%}")
print(f"P(B lebih baik dari A)            = {np.mean(tB > tA):.3f}")              #<4>
print(f"kenaikan relatif: median {np.median(lift):.1%}, "
      f"IK95% [{np.percentile(lift, 2.5):.1%}, {np.percentile(lift, 97.5):.1%}]")
print(f"P(kenaikan relatif > 10%)         = {np.mean(lift > 0.10):.3f}")
print(f"kerugian harapan bila pilih B     = {np.mean(np.maximum(tA - tB, 0)):.5f}")  #<5>
print(f"kerugian harapan bila pilih A     = {np.mean(np.maximum(tB - tA, 0)):.5f}")

z, p = proportions_ztest([k_B, k_A], [n_B, n_A])    # pembanding frequentist  #<6>
print(f"\nuji z dua proporsi: z = {z:.2f}, p (dua arah) = {p:.3f}")
