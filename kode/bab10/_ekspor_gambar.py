"""Bangkitkan berkas .dat untuk gambar Bab 10 (jalankan dari folder kode/bab10)."""
import pathlib, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from data_kelulusan import buat_data
from data_kunjungan import buat_data as data_kunjungan
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab10"; OUT.mkdir(parents=True, exist_ok=True)
df = buat_data()
rng = np.random.default_rng(1)
df.assign(yj=df.lulus + rng.uniform(-0.04, 0.04, len(df)))[["ipk1", "yj"]].to_csv(
    OUT / "lulus-titik.dat", sep=" ", index=False, float_format="%.3f")
lpm = smf.ols("lulus ~ ipk1", df).fit(); lg = smf.logit("lulus ~ ipk1", df).fit(disp=0)
g = pd.DataFrame({"ipk1": np.linspace(1.5, 4, 101)})
m = smf.glm("lulus ~ ipk1 + kerja + beasiswa + jarak", df, family=sm.families.Binomial()).fit()
p0 = m.predict(g.assign(kerja=0, beasiswa=0, jarak=10)); p1 = m.predict(g.assign(kerja=1, beasiswa=0, jarak=10))
np.savetxt(OUT / "lulus-kurva.dat", np.c_[g.ipk1, lpm.predict(g), lg.predict(g), p0, p1], fmt="%.4f",
           header="x lpm logit kerja0 kerja1", comments="")
d = data_kunjungan()
d["laju"] = d.kunjungan
grp = d.groupby(["puskesmas", "senin", "hujan"]).kunjungan.agg(["mean", "var", "count"])
grp[grp["count"] >= 5][["mean", "var"]].to_csv(OUT / "rerata-varians.dat", sep=" ", index=False, float_format="%.3f")
print(grp["mean"].max(), grp["var"].max(), (p1 - p0).min())
