import numpy as np

rng = np.random.default_rng(80)
n = 30
x = rng.uniform(2, 16, n).round(1)                  # jam belajar per minggu  #<1>
y = 50 + 2.5 * x + rng.normal(0, 6, n)              # nilai ujian; beta1 = 2,5

b1 = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)   #<2>
b0 = y.mean() - b1 * x.mean()
print(f"rumus tertutup : b0 = {b0:.3f}, b1 = {b1:.3f}")

X = np.column_stack([np.ones(n), x])                # matriks desain [1, x]  #<3>
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f"np.linalg.lstsq: b0 = {beta[0]:.3f}, b1 = {beta[1]:.3f}")

e = y - X @ beta                                    # residual  #<4>
print(f"jumlah residual = {e.sum():.2e}, jumlah x*residual = {(x * e).sum():.2e}")
s = np.sqrt(e @ e / (n - 2))                        # taksiran sigma  #<5>
se_b1 = s / np.sqrt(np.sum((x - x.mean()) ** 2))
r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)
print(f"s = {s:.3f}, se(b1) = {se_b1:.3f}, R^2 = {r2:.3f}")
