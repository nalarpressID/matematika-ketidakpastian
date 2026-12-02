import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from data_desa import buat_data

X, y = buat_data()
X, y = X.to_numpy(), y.to_numpy()
X_uji, y_uji = (a.to_numpy() for a in buat_data(n=5000, seed=999))  # data uji besar  #<1>

def cv_mse(alpha, k=5, seed=0):
    lipat = np.random.default_rng(seed).permutation(len(y)) % k  # label lipatan  #<2>
    galat = []
    for j in range(k):
        latih, val = lipat != j, lipat == j
        sk = StandardScaler().fit(X[latih])         # skala dari data latih saja  #<3>
        m = Ridge(alpha=alpha).fit(sk.transform(X[latih]), y[latih])
        galat.append(np.mean((m.predict(sk.transform(X[val])) - y[val]) ** 2))
    return np.mean(galat)

alphas = np.logspace(-2, 3, 26)
cv = np.array([cv_mse(a) for a in alphas])
sk = StandardScaler().fit(X)
uji = np.array([np.mean((Ridge(alpha=a).fit(sk.transform(X), y).predict(sk.transform(X_uji)) - y_uji) ** 2)
                for a in alphas])                                        #<4>
print(f"{'alpha':>9}{'MSE CV':>9}{'MSE uji':>9}")
for a, c, u in list(zip(alphas, cv, uji))[::5]:
    print(f"{a:9.2f}{c:9.2f}{u:9.2f}")
print(f"alpha pilihan CV = {alphas[cv.argmin()]:.2f} (MSE uji {uji[cv.argmin()]:.2f}); "
      f"alpha terbaik menurut data uji = {alphas[uji.argmin()]:.2f} (MSE uji {uji.min():.2f})")
