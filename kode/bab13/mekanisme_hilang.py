import numpy as np
from scipy.special import expit
from scipy.stats import norm

rng = np.random.default_rng(130)
n, ulang = 500, 2000


def bangkitkan(rng):
    pend = np.clip(np.round(rng.normal(10, 3, n)), 0, 18)  # lama sekolah (tahun)  #<1>
    logy = 0.8 + 0.12 * pend + rng.normal(0, 0.5, n)
    return pend, np.exp(logy)                              # pendapatan, juta Rp/bulan


def rerata_populasi():
    """E[pendapatan] eksak: jumlahkan atas sebaran diskret lama sekolah."""
    k = np.arange(19)
    p = norm.cdf(k + 0.5, 10, 3) - norm.cdf(k - 0.5, 10, 3)
    p[0], p[-1] = norm.cdf(0.5, 10, 3), norm.sf(17.5, 10, 3)
    return np.sum(p * np.exp(0.8 + 0.12 * k)) * np.exp(0.5**2 / 2)


def hilang(mekanisme, pend, y, rng):                                    #<2>
    if mekanisme == "MCAR":
        p = np.full(n, 0.3)
    elif mekanisme == "MAR":
        p = expit(-1.0 + 0.45 * (pend - 10))           # bergantung pada yang teramati
    else:
        p = expit(-1.0 + 1.6 * (np.log(y) - 2.0))  # bergantung pada nilai yang hilang
    return rng.random(n) < p


def imputasi_regresi(pend, y, h, rng):                                  #<3>
    X = np.c_[np.ones(n), pend]
    b, *_ = np.linalg.lstsq(X[~h], np.log(y[~h]), rcond=None)
    s = np.std(np.log(y[~h]) - X[~h] @ b, ddof=2)
    isi = y.copy()
    isi[h] = np.exp(X[h] @ b + rng.normal(0, s, h.sum()))       # tambahkan derau acak
    return isi


if __name__ == "__main__":
    print(f"{'mekanisme':<10}{'% hilang':>9}{'bias kasus lengkap':>20}{'bias imputasi regresi':>23}")
    for mek in ["MCAR", "MAR", "MNAR"]:
        hasil = []
        for _ in range(ulang):
            pend, y = bangkitkan(rng)
            h = hilang(mek, pend, y, rng)
            benar = y.mean()                         # rerata seandainya lengkap  #<4>
            hasil.append((benar, h.mean(), y[~h].mean() - benar,
                          imputasi_regresi(pend, y, h, rng).mean() - benar))
        m, p, b_cc, b_ir = np.mean(hasil, axis=0)
        print(f"{mek:<10}{100 * p:9.1f}{b_cc:20.3f}{b_ir:23.3f}")
    print(f"rerata pendapatan data lengkap, dirata-ratakan: {m:.2f} juta Rp/bulan")
