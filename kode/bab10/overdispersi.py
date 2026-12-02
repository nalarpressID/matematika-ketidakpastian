import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(102)
n, R, beta = 300, 1000, 0.25
kena = {"Poisson": 0, "quasi-Poisson": 0, "binomial negatif": 0}
for _ in range(R):
    x = rng.integers(0, 2, n)                            # mis. hari hujan  #<1>
    mu = np.exp(np.log(20) + beta * x)
    y = rng.poisson(rng.gamma(4, mu / 4))            # overdispersi: var = mu + mu^2/4
    X = sm.add_constant(x)
    hasil = {"Poisson": sm.GLM(y, X, family=sm.families.Poisson()).fit(),
             "quasi-Poisson": sm.GLM(y, X, family=sm.families.Poisson()).fit(scale="X2"),  #<2>
             "binomial negatif": sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=0.25)).fit()}
    for k, m in hasil.items():
        lo, hi = m.conf_int()[1]
        kena[k] += lo <= beta <= hi
for k, v in kena.items():                                 #<3>
    print(f"cakupan IK 95% ({k:<16}): {v / R:.3f}")
