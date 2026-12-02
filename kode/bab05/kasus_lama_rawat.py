import numpy as np
from scipy import stats

rng = np.random.default_rng(31)
x = rng.gamma(shape=2.5, scale=1.6, size=150)    # data yang sama dengan Kode 5.4

kandidat = {                                         #<1>
    "eksponensial": (stats.expon, dict(floc=0)),
    "gamma":        (stats.gamma, dict(floc=0)),
    "lognormal":    (stats.lognorm, dict(floc=0)),
}
print(f"{'model':<13}{'param':>6}{'log-lik':>10}{'AIC':>9}{'P(X > 7)':>10}")
for nama, (dist, opsi) in kandidat.items():
    par = dist.fit(x, **opsi)                         # MLE
    ll = dist.logpdf(x, *par).sum()
    k = len(par) - 1                                  # loc ditetapkan 0  #<2>
    print(f"{nama:<13}{k:6d}{ll:10.2f}{2 * k - 2 * ll:9.2f}{dist.sf(7, *par):10.3f}")  #<3>
print(f"{'empiris':<13}{'':6}{'':10}{'':9}{np.mean(x > 7):10.3f}")
print(f"{'sebenarnya':<13}{'':6}{'':10}{'':9}{stats.gamma(2.5, scale=1.6).sf(7):10.3f}")
