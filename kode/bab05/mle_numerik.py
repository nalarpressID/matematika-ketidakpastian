import numpy as np
from scipy import stats, optimize

rng = np.random.default_rng(31)
x = rng.gamma(shape=2.5, scale=1.6, size=150)    # lama rawat inap (hari)  #<1>

def nll(theta):                                  # negatif log-likelihood Gamma  #<2>
    log_k, log_s = theta                      # parameter di skala log: selalu positif
    return -stats.gamma(a=np.exp(log_k), scale=np.exp(log_s)).logpdf(x).sum()

hasil = optimize.minimize(nll, x0=[0.0, 0.0], method="BFGS")      #<3>
k_hat, s_hat = np.exp(hasil.x)
print(f"konvergen: {hasil.success}, iterasi: {hasil.nit}")
print(f"MLE dari nol : shape = {k_hat:.3f}, scale = {s_hat:.3f}, NLL = {hasil.fun:.3f}")

k2, _, s2 = stats.gamma.fit(x, floc=0)                            #<4>
print(f"stats.gamma.fit: shape = {k2:.3f}, scale = {s2:.3f}")

se_log = np.sqrt(np.diag(hasil.hess_inv))                         #<5>
print(f"galat baku (skala log): {se_log.round(3)}")
print(f"metode momen  : shape = {x.mean()**2 / x.var():.3f}, scale = {x.var() / x.mean():.3f}")
