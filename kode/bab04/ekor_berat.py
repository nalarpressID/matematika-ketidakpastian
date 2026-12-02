import numpy as np

rng = np.random.default_rng(12)
n_maks = 100_000
cauchy = rng.standard_cauchy(n_maks)                 # tidak punya ekspektasi  #<1>
pareto = rng.pareto(1.5, n_maks) + 1          # ekspektasi 3, varians tak hingga  #<2>
normal = rng.normal(0, 1, n_maks)
idx = np.array([100, 1_000, 10_000, 100_000])
for nama, x in [("normal(0,1)", normal), ("Pareto(1.5), E=3", pareto), ("Cauchy", cauchy)]:
    lari = np.cumsum(x)[idx - 1] / idx               # rerata berjalan  #<3>
    print(f"{nama:<17}" + "".join(f"{v:9.3f}" for v in lari))
print(f"{'n =':<17}" + "".join(f"{v:9d}" for v in idx))
