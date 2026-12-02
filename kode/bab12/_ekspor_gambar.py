"""Bangkitkan berkas .dat untuk gambar Bab 12 (jalankan dari folder kode/bab12)."""
import pathlib, numpy as np
from sklearn.linear_model import Ridge, lasso_path
from sklearn.preprocessing import StandardScaler
from data_desa import buat_data
import validasi_silang as vs                       # menjalankan ulang perhitungan CV
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab12"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(120); f = lambda x: np.sin(2 * np.pi * x)
xl = rng.uniform(0, 1, 20); yl = f(xl) + rng.normal(0, 0.3, 20)
xu = rng.uniform(0, 1, 10_000); yu = f(xu) + rng.normal(0, 0.3, 10_000)
np.savetxt(OUT / "poli-titik.dat", np.c_[xl, yl], fmt="%.4f", header="x y", comments="")
g = np.linspace(0, 1, 300); kol = [g, f(g)]
for d in (1, 3, 12):
    b, *_ = np.linalg.lstsq(np.vander(xl, d + 1), yl, rcond=None); kol.append(np.vander(g, d + 1) @ b)
np.savetxt(OUT / "poli-kurva.dat", np.c_[tuple(kol)], fmt="%.4f", header="x f d1 d3 d12", comments="")
rows = []
for d in range(0, 16):
    b, *_ = np.linalg.lstsq(np.vander(xl, d + 1), yl, rcond=None)
    rows.append((d, np.mean((np.vander(xl, d + 1) @ b - yl) ** 2), np.mean((np.vander(xu, d + 1) @ b - yu) ** 2)))
np.savetxt(OUT / "poli-mse.dat", rows, fmt="%.5f", header="d latih uji", comments="")
X, y = buat_data(); Z = StandardScaler().fit_transform(X); yc = (y - y.mean()).to_numpy()
al = np.logspace(-1, 4, 60)
R = np.array([Ridge(alpha=a).fit(Z, yc).coef_ for a in al])
np.savetxt(OUT / "jalur-ridge.dat", np.c_[np.log10(al), R], fmt="%.4f",
           header="la " + " ".join(f"b{j}" for j in range(50)), comments="")
la, L, _ = lasso_path(Z, yc, alphas=np.logspace(-2.5, 0.6, 60), max_iter=100_000)
np.savetxt(OUT / "jalur-lasso.dat", np.c_[np.log10(la), L.T], fmt="%.4f",
           header="la " + " ".join(f"b{j}" for j in range(50)), comments="")
np.savetxt(OUT / "cv.dat", np.c_[np.log10(vs.alphas), vs.cv, vs.uji], fmt="%.4f", header="la cv uji", comments="")
print(R.min(), R.max(), L.min(), L.max(), [r[1:] for r in rows][:5])
