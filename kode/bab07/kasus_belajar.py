import numpy as np
import pandas as pd
from scipy import stats

# Eksperimen lanjutan: 240 siswa diacak ke dua metode  #<1>
rng = np.random.default_rng(8)
kelompok = rng.permutation(np.repeat(["lama", "baru"], 120))
nilai = rng.normal(70, 10, size=240) + 3.5 * (kelompok == "baru")
df = pd.DataFrame({"kelompok": kelompok, "nilai": nilai.clip(0, 100).round(1)})
ring = df.groupby("kelompok")["nilai"].agg(["count", "mean", "std"]).round(2)
print(ring)

x, y = df.nilai[df.kelompok == "baru"].to_numpy(), df.nilai[df.kelompok == "lama"].to_numpy()
t = stats.ttest_ind(x, y, equal_var=False)                                    #<2>
ci = t.confidence_interval(0.95)
print(f"\nselisih rerata = {x.mean() - y.mean():.2f} poin, "
      f"IK95% [{ci.low:.2f}, {ci.high:.2f}], t = {t.statistic:.2f}, p = {t.pvalue:.4f}")

def cohen_d(x, y, axis=-1):                                                     #<3>
    sp = np.sqrt((x.var(ddof=1, axis=axis) + y.var(ddof=1, axis=axis)) / 2)
    return (x.mean(axis=axis) - y.mean(axis=axis)) / sp

bd = stats.bootstrap((x, y), cohen_d, vectorized=True, n_resamples=5000,
                     rng=np.random.default_rng(81))
print(f"Cohen's d = {cohen_d(x, y):.2f}, IK95% bootstrap (BCa) "
      f"[{bd.confidence_interval.low:.2f}, {bd.confidence_interval.high:.2f}]")

perm = stats.permutation_test((x, y), lambda a, b, axis: a.mean(axis) - b.mean(axis),  #<4>
                              vectorized=True, n_resamples=20_000,
                              rng=np.random.default_rng(82))
print(f"p-value permutasi = {perm.pvalue:.4f}")
