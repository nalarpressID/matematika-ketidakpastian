"""Bangkitkan berkas .dat untuk gambar Bab 9 (jalankan dari folder kode/bab09)."""
import pathlib, numpy as np, pandas as pd
import statsmodels.formula.api as smf
from data_pendidikan import buat_data
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab09"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(90); n = 1000
k = rng.normal(0, 1, n); les = (rng.random(n) < 1 / (1 + np.exp(-(-0.3 + 1.2 * k)))).astype(int)
nilai = 70 + 2.0 * les + 6.0 * k + rng.normal(0, 5, n)
d = pd.DataFrame({"les": les, "k": k, "nilai": nilai})
d.iloc[:400].to_csv(OUT / "konfonder.dat", sep=" ", index=False, float_format="%.3f")
m = smf.ols("nilai ~ les + k", d).fit(); print(m.params)
df = buat_data(); S = "C(sekolah, Treatment('negeri'))"
m3 = smf.ols(f"nilai ~ les * ses + jam + {S}", df).fit()
g = pd.DataFrame({"ses": np.linspace(-2, 2, 41)})
p0 = m3.predict(g.assign(les=0, jam=8.0, sekolah="negeri")); p1 = m3.predict(g.assign(les=1, jam=8.0, sekolah="negeri"))
np.savetxt(OUT / "interaksi.dat", np.c_[g.ses, p0, p1], fmt="%.4f", header="ses p0 p1", comments="")
print(p0.iloc[[0, -1]].values, p1.iloc[[0, -1]].values)
