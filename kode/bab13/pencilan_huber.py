import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(132)
n, ulang = 100, 1000
norma = {"OLS": None, "Huber": sm.robust.norms.HuberT(t=1.345),
         "Tukey": sm.robust.norms.TukeyBiweight(c=4.685)}


def taksir(x, y, nama):
    X = sm.add_constant(x)
    if nama == "OLS":
        return sm.OLS(y, X).fit().params[1]
    return sm.RLM(y, X, M=norma[nama]).fit().params[1]                    #<1>


print(f"{'kontaminasi':<12}{'metode':<7}{'rerata b1':>10}{'sd b1':>8}{'RMSE':>8}")
for frac in [0.0, 0.05, 0.15]:
    hasil = {k: [] for k in norma}
    for _ in range(ulang):
        x = rng.uniform(0, 10, n)
        y = 2 + 0.5 * x + rng.normal(0, 1, n)              # kemiringan sebenarnya 0,5
        k = rng.random(n) < frac * (x > 5) * 2    # salah ketik di separuh kanan  #<2>
        y[k] -= rng.uniform(8, 12, k.sum())
        for nama in norma:
            hasil[nama].append(taksir(x, y, nama))
    for nama, b in hasil.items():
        b = np.array(b)
        print(f"{100 * frac:10.0f}% {nama:<7}{b.mean():10.3f}{b.std():8.3f}"
              f"{np.sqrt(np.mean((b - 0.5) ** 2)):8.3f}")
