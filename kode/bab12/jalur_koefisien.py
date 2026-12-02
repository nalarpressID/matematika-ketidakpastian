import numpy as np
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler
from data_desa import buat_data, BETA

X, y = buat_data()                                       # 80 desa, 50 indikator  #<1>
Z = StandardScaler().fit_transform(X)             # skala sama untuk semua kolom  #<2>
yc = y - y.mean()
benar = BETA * X.std(ddof=0).to_numpy()             # koefisien sebenarnya, skala baku

ols = LinearRegression().fit(Z, yc)
print(f"sebenarnya x01..x06: {benar[:6].round(2)}")
print(f"OLS        x01..x06: {ols.coef_[:6].round(2)}, |koef| x07..x50 rerata {np.abs(ols.coef_[6:]).mean():.2f}")

for nama, model, alphas, opsi in [("Ridge", Ridge, [1, 10, 100, 1000], {}),       #<3>
                                  ("Lasso", Lasso, [0.05, 0.2, 0.5, 1.0], {"max_iter": 100_000})]:
    for a in alphas:
        b = model(alpha=a, **opsi).fit(Z, yc).coef_
        print(f"{nama} alpha={a:<6}: x01..x06 {b[:6].round(2)}, "
              f"nol {np.sum(b == 0):2d}, |koef| x07..x50 {np.abs(b[6:]).mean():.2f}")  #<4>
