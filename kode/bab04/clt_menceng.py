import numpy as np
from scipy import stats

rng = np.random.default_rng(8)
mu, sigma = 5.0, 5.0                 # waktu tunggu eksponensial, rerata 5 menit  #<1>
print("   n   skewness rerata   P(|Z| < 1.96)   P(Z > 1.645)")
for n in [1, 2, 5, 30, 200]:
    rerata = rng.exponential(mu, size=(50_000, n)).mean(axis=1)
    z = (rerata - mu) / (sigma / np.sqrt(n))                      #<2>
    print(f"{n:4d}   {stats.skew(rerata):15.3f}   {np.mean(np.abs(z) < 1.96):13.4f}"
          f"   {np.mean(z > 1.645):12.4f}")
print("normal baku:              0.9500         0.0500")            #<3>
