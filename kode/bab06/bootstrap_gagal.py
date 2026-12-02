import numpy as np

rng = np.random.default_rng(16)
theta, n = 10.0, 50
x = rng.uniform(0, theta, size=n)                 # taksir batas atas theta  #<1>
maks = x.max()

B = 10_000
maks_boot = x[rng.integers(0, n, size=(B, n))].max(axis=1)
print(f"maksimum sampel = {maks:.3f}")
print(f"proporsi bootstrap yang sama persis dengan maksimum sampel: "
      f"{np.mean(maks_boot == maks):.3f}")                       #<2>
print(f"teori 1 - (1 - 1/n)^n = {1 - (1 - 1 / n) ** n:.3f}")

# distribusi sampling yang sebenarnya: theta - maks, dari 10.000 sampel baru  #<3>
maks_baru = rng.uniform(0, theta, size=(B, n)).max(axis=1)
print(f"P(maks sampel = theta) sebenarnya: {np.mean(maks_baru == theta):.3f}")
print(f"kuantil 2,5% & 97,5% dari theta - maks (sebenarnya): "
      f"{np.percentile(theta - maks_baru, [2.5, 97.5]).round(3)}")
print(f"kuantil 2,5% & 97,5% dari maks - maks_boot (bootstrap): "
      f"{np.percentile(maks - maks_boot, [2.5, 97.5]).round(3)}")
