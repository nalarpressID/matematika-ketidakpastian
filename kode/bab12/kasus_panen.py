import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.model_selection import KFold, cross_val_score
from data_desa import buat_data

X, y = buat_data()                               # 80 desa untuk membangun model  #<1>
X_uji, y_uji = buat_data(n=5000, seed=999)         # "masa depan" untuk evaluasi akhir
kf = KFold(n_splits=5, shuffle=True, random_state=12)

model = {
    "OLS": make_pipeline(StandardScaler(), LinearRegression()),                 #<2>
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 50), cv=kf)),
    "Lasso": make_pipeline(StandardScaler(), LassoCV(cv=kf, max_iter=100_000, random_state=0)),
}
print(f"{'model':<6}{'RMSE CV':>9}{'RMSE uji':>10}{'alpha':>8}{'koef != 0':>11}")
for nama, m in model.items():
    cv = -cross_val_score(m, X, y, cv=kf, scoring="neg_root_mean_squared_error").mean()  #<3>
    m.fit(X, y)
    rmse = np.sqrt(np.mean((m.predict(X_uji) - y_uji) ** 2))
    est = m[-1]
    alpha = getattr(est, "alpha_", np.nan)
    print(f"{nama:<6}{cv:9.2f}{rmse:10.2f}{alpha:8.3f}{np.sum(est.coef_ != 0):11d}")

lasso = model["Lasso"][-1]                                                     #<4>
terpilih = X.columns[lasso.coef_ != 0]
print("\nindikator yang dipilih Lasso:", ", ".join(terpilih))
print("koefisien (skala baku):", np.round(lasso.coef_[lasso.coef_ != 0], 2))
