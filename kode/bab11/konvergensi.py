import numpy as np

rng = np.random.default_rng(24)
x = rng.poisson(7.3, size=24)

def log_post(t):
    return x.sum() * t - x.size * np.exp(t) - 0.5 * ((t - np.log(6)) / 0.5) ** 2

def metropolis(n_iter, langkah, awal, rng):
    rantai, cur, lp, terima = np.empty(n_iter), awal, log_post(awal), 0
    for i in range(n_iter):
        u = cur + rng.normal(0, langkah)
        lu = log_post(u)
        if np.log(rng.random()) < lu - lp:
            cur, lp, terima = u, lu, terima + 1
        rantai[i] = cur
    return np.exp(rantai), terima / n_iter

def ess(r):                                      # ukuran sampel efektif (kasar)  #<1>
    r = r - r.mean()
    ac = np.correlate(r, r, "full")[r.size - 1:] / (r.var() * r.size)
    batas = np.argmax(ac < 0.05)
    return r.size / (1 + 2 * ac[1:batas].sum())

rng = np.random.default_rng(112)
print(f"{'langkah':>8}{'penerimaan':>12}{'rerata':>9}{'ESS':>8}")
for langkah in [0.005, 0.15, 3.0]:         # terlalu kecil, wajar, terlalu besar  #<2>
    lam, tr = metropolis(5000, langkah, np.log(2.0), rng)
    print(f"{langkah:8.3f}{tr:12.2f}{lam[1000:].mean():9.3f}{ess(lam[1000:]):8.0f}")

rantai = np.array([metropolis(3000, 0.15, np.log(a), rng)[0][500:]  #<3>
                   for a in (1, 4, 12, 30)])
B = rantai.shape[1] * rantai.mean(axis=1).var(ddof=1)        # varians antar-rantai
W = rantai.var(axis=1, ddof=1).mean()                         # varians dalam rantai
n = rantai.shape[1]
rhat = np.sqrt(((n - 1) / n * W + B / n) / W)
print(f"\n4 rantai dari titik awal 1, 4, 12, 30: rerata {rantai.mean(axis=1).round(3)}, R-hat = {rhat:.4f}")
