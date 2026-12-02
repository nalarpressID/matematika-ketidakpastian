import numpy as np
import statsmodels.api as sm

rng = np.random.default_rng(80)                   # data yang sama dengan Kode 8.1
x = rng.uniform(2, 16, 30).round(1)
y = 50 + 2.5 * x + rng.normal(0, 6, 30)
x2, y2 = np.append(x, 40.0), np.append(y, 70.0)  # satu mahasiswa: 40 jam, nilai 70  #<1>

for nama, (xx, yy) in [("tanpa titik baru", (x, y)), ("dengan titik baru", (x2, y2))]:
    m = sm.OLS(yy, sm.add_constant(xx)).fit()
    print(f"{nama:<18}: b1 = {m.params[1]:.3f} (se {m.bse[1]:.3f}), R^2 = {m.rsquared:.3f}")

inf = sm.OLS(y2, sm.add_constant(x2)).fit().get_influence()       #<2>
h, cook = inf.hat_matrix_diag, inf.cooks_distance[0]
print(f"leverage titik baru = {h[-1]:.3f} (rerata leverage = {h.mean():.3f})")
print(f"jarak Cook titik baru = {cook[-1]:.2f}; maksimum titik lain = {cook[:-1].max():.2f}")
