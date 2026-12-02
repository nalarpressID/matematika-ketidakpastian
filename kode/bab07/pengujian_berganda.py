import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(2024)
m, m1, n = 1000, 100, 50                 # 1.000 hipotesis, 100 punya efek nyata  #<1>
efek = np.r_[np.full(m1, 0.5), np.zeros(m - m1)]
a = rng.normal(0, 1, size=(m, n))
b = rng.normal(efek[:, None], 1, size=(m, n))
p = stats.ttest_ind(b, a, axis=1).pvalue
nyata = efek > 0

print(f"{'metode':<14}{'temuan':>8}{'benar':>7}"
      f"{'palsu':>7}{'FDP':>7}{'daya':>7}")
aturan = {"tanpa koreksi": p < 0.05,
          "Bonferroni": multipletests(p, alpha=0.05, method="bonferroni")[0],   #<2>
          "BH (FDR)": multipletests(p, alpha=0.05, method="fdr_bh")[0]}        #<3>
for nama, tolak in aturan.items():
    benar, palsu = np.sum(tolak & nyata), np.sum(tolak & ~nyata)
    print(f"{nama:<14}{tolak.sum():8d}{benar:7d}{palsu:7d}"
          f"{palsu / max(tolak.sum(), 1):7.3f}{benar / m1:7.3f}")
