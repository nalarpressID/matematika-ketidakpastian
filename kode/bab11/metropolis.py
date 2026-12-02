import numpy as np

rng = np.random.default_rng(24)
x = rng.poisson(7.3, size=24)                  # data IGD yang sama dengan Bab 5  #<1>

def log_post(log_lam):                         # log posterior, sampai konstanta  #<2>
    log_lik = x.sum() * log_lam - x.size * np.exp(log_lam)        # Poisson
    log_prior = -0.5 * ((log_lam - np.log(6)) / 0.5) ** 2    # prior: lambda sekitar 6
    return log_lik + log_prior

def metropolis(n_iter, langkah, awal, rng):
    rantai = np.empty(n_iter)
    cur, lp_cur, terima = awal, log_post(awal), 0
    for t in range(n_iter):
        usul = cur + rng.normal(0, langkah)          # usulan acak simetris  #<3>
        lp_usul = log_post(usul)
        if np.log(rng.random()) < lp_usul - lp_cur:  # terima dengan peluang min(1, rasio)  #<4>
            cur, lp_cur, terima = usul, lp_usul, terima + 1
        rantai[t] = cur
    return np.exp(rantai), terima / n_iter

rng = np.random.default_rng(111)
lam, tr = metropolis(20_000, langkah=0.15, awal=np.log(2.0), rng=rng)
sampel = lam[1000:]                         # buang 1.000 iterasi awal (burn-in)  #<5>
print(f"tingkat penerimaan = {tr:.2f}")
print(f"posterior lambda: rerata {sampel.mean():.3f}, sd {sampel.std():.3f}, "
      f"IK95% [{np.percentile(sampel, 2.5):.3f}, {np.percentile(sampel, 97.5):.3f}]")

g = np.linspace(-0.5, 3.5, 4001)                     # pemeriksaan dengan grid  #<6>
lp = log_post(g)
w = np.exp(lp - lp.max())
w /= w.sum()
print(f"grid           : rerata {np.sum(np.exp(g) * w):.3f}, "
      f"sd {np.sqrt(np.sum(np.exp(g) ** 2 * w) - np.sum(np.exp(g) * w) ** 2):.3f}")
print(f"MLE (Bab 5)    : {x.mean():.3f}, galat baku {np.sqrt(x.mean() / x.size):.3f}")
