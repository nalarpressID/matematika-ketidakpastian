import numpy as np
from scipy import stats

rng = np.random.default_rng(24)
x = rng.poisson(7.3, size=24)                # kedatangan pasien IGD, 24 jam  #<1>
print("data:", x)
print(f"n = {x.size}, jumlah = {x.sum()}, rerata = {x.mean():.3f}")

def loglik(lam):                             # log-likelihood Poisson  #<2>
    return stats.poisson(lam).logpmf(x).sum()

grid = np.linspace(4, 11, 7001)
ll = np.array([loglik(l) for l in grid])
print(f"lambda yang memaksimumkan log-likelihood (grid): {grid[ll.argmax()]:.3f}")  #<3>

# kelengkungan di puncak -> galat baku  #<4>
h, lh = 1e-3, x.mean()
d2 = (loglik(lh + h) - 2 * loglik(lh) + loglik(lh - h)) / h**2
print(f"turunan kedua di puncak = {d2:.3f}; galat baku = {1 / np.sqrt(-d2):.3f}")
print(f"rumus sqrt(lambda/n)    = {np.sqrt(lh / x.size):.3f}")
