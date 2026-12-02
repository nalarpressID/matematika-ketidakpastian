import numpy as np
from scipy import stats
from data_umkm import buat_data

df = buat_data()
d, l = df[df.daring], df[~df.daring]
print(df.groupby("daring")[["omzet", "laba"]].median().round(2))      #<1>
print(f"n daring = {len(d)}, n luring = {len(l)}")

rng = np.random.default_rng(616)
B = 10_000
# (a) selisih median laba daring - luring: bootstrap setiap kelompok terpisah  #<2>
bd = np.median(d.laba.to_numpy()[rng.integers(0, len(d), (B, len(d)))], axis=1)
bl = np.median(l.laba.to_numpy()[rng.integers(0, len(l), (B, len(l)))], axis=1)
selisih = bd - bl
print(f"\nselisih median laba = {d.laba.median() - l.laba.median():.2f}")
print(f"  interval persentil 95%: {np.percentile(selisih, [2.5, 97.5]).round(2)}")

# (b) margin agregat = total laba / total omzet: statistik rasio  #<3>
def margin(omzet, laba, axis=-1):
    return laba.sum(axis=axis) / omzet.sum(axis=axis)

m_hat = margin(df.omzet.to_numpy(), df.laba.to_numpy())
print(f"\nmargin agregat = {m_hat:.4f}")
for metode in ["percentile", "BCa"]:                                    #<4>
    res = stats.bootstrap((df.omzet.to_numpy(), df.laba.to_numpy()), margin,
                          paired=True, vectorized=True, n_resamples=B,
                          method=metode, rng=np.random.default_rng(617))
    ci = res.confidence_interval
    print(f"  {metode:<10}: [{ci.low:.4f}, {ci.high:.4f}], se = {res.standard_error:.4f}")
