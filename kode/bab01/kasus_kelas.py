import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
# 8 kelas x 35 siswa; SEMUA kelas berasal dari proses yang sama  #<1>
siswa = pd.DataFrame({
    "kelas": np.repeat([f"K{i}" for i in range(1, 9)], 35),
    "kemampuan": rng.normal(70, 8, 8 * 35),
})
siswa["uts"] = siswa["kemampuan"] + rng.normal(0, 6, len(siswa))  #<2>
siswa["uas"] = siswa["kemampuan"] + rng.normal(0, 6, len(siswa))

rerata = siswa.groupby("kelas")[["uts", "uas"]].mean().round(1)
rerata["peringkat_uts"] = rerata["uts"].rank(ascending=False, method="first").astype(int)
rerata["peringkat_uas"] = rerata["uas"].rank(ascending=False, method="first").astype(int)
print(rerata.sort_values("uts", ascending=False))

# regresi ke rerata pada tingkat siswa  #<3>
atas = siswa["uts"] >= siswa["uts"].quantile(0.9)
print(f"\n10% teratas UTS: rerata UTS {siswa.loc[atas, 'uts'].mean():.1f}, "
      f"rerata UAS {siswa.loc[atas, 'uas'].mean():.1f}")
bawah = siswa["uts"] <= siswa["uts"].quantile(0.1)
print(f"10% terbawah UTS: rerata UTS {siswa.loc[bawah, 'uts'].mean():.1f}, "
      f"rerata UAS {siswa.loc[bawah, 'uas'].mean():.1f}")
