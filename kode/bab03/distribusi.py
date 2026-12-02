import numpy as np
from scipy import stats

rng = np.random.default_rng(3)
model = {                                                   #<1>
    "Binomial(n=20, p=0.3)": stats.binom(20, 0.3),
    "Poisson(lambda=4)":     stats.poisson(4),
    "Normal(165, 7^2)":      stats.norm(165, 7),
    "Eksponensial(laju=4)":  stats.expon(scale=1 / 4),
}
print(f"{'distribusi':<23}{'E[X]':>8}{'rerata sim':>12}{'Var(X)':>9}{'var sim':>9}")
for nama, d in model.items():
    x = d.rvs(size=100_000, random_state=rng)               #<2>
    print(f"{nama:<23}{d.mean():8.3f}{x.mean():12.3f}"
          f"{d.var():9.3f}{x.var():9.3f}")

print()
b, z = model["Binomial(n=20, p=0.3)"], model["Normal(165, 7^2)"]
print(f"P(X = 6)  binomial     = {b.pmf(6):.4f}")           #<3>
print(f"P(X <= 3) binomial     = {b.cdf(3):.4f}")
print(f"P(158 < T < 172) normal = {z.cdf(172) - z.cdf(158):.4f}")
print(f"kuantil 0.975 normal    = {z.ppf(0.975):.2f}")      #<4>
