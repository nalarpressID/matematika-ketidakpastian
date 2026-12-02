import numpy as np
from scipy import stats

rng = np.random.default_rng(81)
n, R = 30, 10_000
x = rng.uniform(2, 16, n).round(1)          # x tetap; yang berulang hanya galat  #<1>
Sxx = np.sum((x - x.mean()) ** 2)

Y = 50 + 2.5 * x + rng.normal(0, 6, size=(R, n))    # 10.000 dataset sekaligus  #<2>
b1 = ((x - x.mean()) * (Y - Y.mean(axis=1, keepdims=True))).sum(axis=1) / Sxx
b0 = Y.mean(axis=1) - b1 * x.mean()
e = Y - (b0[:, None] + b1[:, None] * x)
s = np.sqrt((e**2).sum(axis=1) / (n - 2))
se = s / np.sqrt(Sxx)

print(f"rerata b1 = {b1.mean():.4f} (sebenarnya 2,5)")
print(f"sd b1 dari simulasi = {b1.std(ddof=1):.4f}")
print(f"rumus sigma/sqrt(Sxx) = {6 / np.sqrt(Sxx):.4f}; rerata se taksiran = {se.mean():.4f}")  #<3>
t = stats.t.ppf(0.975, n - 2)
print(f"cakupan IK 95% untuk beta1 = {np.mean(np.abs(b1 - 2.5) <= t * se):.3f}")  #<4>
