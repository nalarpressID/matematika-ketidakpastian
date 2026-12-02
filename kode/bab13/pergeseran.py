import numpy as np

rng = np.random.default_rng(136)
f = lambda x: 30 * np.log1p(x)               # hubungan sebenarnya: hasil makin landai


def sampel(n, a, b):
    x = rng.uniform(a, b, n)
    return x, f(x) + rng.normal(0, 3, n)


x, y = sampel(300, 0, 4)                # data latih: dosis pupuk 0-4 kuintal/ha  #<1>
b1, b0 = np.polyfit(x, y, 1)
for nama, (a, b) in {"sebaran sama (0-4)": (0, 4), "bergeser (4-8)": (4, 8),
                     "bergeser jauh (8-12)": (8, 12)}.items():           #<2>
    xu, yu = sampel(5000, a, b)
    rmse = np.sqrt(np.mean((b0 + b1 * xu - yu) ** 2))
    print(f"{nama:<22} RMSE = {rmse:6.2f}")
