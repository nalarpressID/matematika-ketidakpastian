import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
n = 200
x = rng.uniform(-2, 2, n)
pasangan = {
    "linear + derau":    0.8 * x + rng.normal(0, 0.6, n),     #<1>
    "monoton tak linear": np.exp(1.2 * x) + rng.normal(0, 0.3, n),
    "lengkung (U)":       x**2 + rng.normal(0, 0.3, n),       #<2>
    "satu pencilan":      rng.normal(0, 1, n),
}
pasangan["satu pencilan"][np.argmax(x)] = 25.0                #<3>

print(f"{'pola':<20}{'Pearson':>9}{'Spearman':>10}")
for nama, y in pasangan.items():
    r, _ = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    print(f"{nama:<20}{r:9.2f}{rho:10.2f}")
