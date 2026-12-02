import numpy as np
from scipy import stats
from mekanisme_hilang import bangkitkan, hilang, rerata_populasi, n

rng = np.random.default_rng(131)
ulang, M = 1000, 20
mu = rerata_populasi()                                       # target: rerata populasi


def tarik_parameter(X, z, rng):                                         #<1>
    """Satu tarikan (b, s) dari posterior regresi dengan prior datar."""
    b, *_ = np.linalg.lstsq(X, z, rcond=None)
    sisa = z - X @ b
    s2 = sisa @ sisa / rng.chisquare(len(z) - X.shape[1])
    return rng.multivariate_normal(b, s2 * np.linalg.inv(X.T @ X)), np.sqrt(s2)


def selang_naif(v):
    se = v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - 1.96 * se, v.mean() + 1.96 * se


kena = {"kasus lengkap": 0, "imputasi tunggal": 0, "imputasi berganda": 0}
lebar = {k: [] for k in kena}
for _ in range(ulang):
    pend, y = bangkitkan(rng)
    h = hilang("MAR", pend, y, rng)
    X = np.c_[np.ones(n), pend]
    q, u = [], []
    for m in range(M):                                                  #<2>
        b, s = tarik_parameter(X[~h], np.log(y[~h]), rng)
        isi = y.copy()
        isi[h] = np.exp(X[h] @ b + rng.normal(0, s, h.sum()))
        q.append(isi.mean()); u.append(isi.var(ddof=1) / n)
        if m == 0:
            sel = {"imputasi tunggal": selang_naif(isi)}                #<3>
    qbar, W, B = np.mean(q), np.mean(u), np.var(q, ddof=1)              #<4>
    T = W + (1 + 1 / M) * B
    df = (M - 1) * (1 + W / ((1 + 1 / M) * B)) ** 2
    t = stats.t.ppf(0.975, df)
    sel["imputasi berganda"] = (qbar - t * np.sqrt(T), qbar + t * np.sqrt(T))
    sel["kasus lengkap"] = selang_naif(y[~h])
    for k, (a, c) in sel.items():
        kena[k] += a <= mu <= c
        lebar[k].append(c - a)

print(f"rerata populasi = {mu:.3f} juta Rp/bulan")
print(f"{'metode':<19}{'cakupan IK 95%':>15}{'lebar rerata':>14}")
for k in kena:
    print(f"{k:<19}{kena[k] / ulang:15.3f}{np.mean(lebar[k]):14.3f}")
