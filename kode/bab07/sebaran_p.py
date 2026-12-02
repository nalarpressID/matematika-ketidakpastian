import numpy as np
from scipy import stats

rng = np.random.default_rng(7)
R, n = 20_000, 25

def satu_studi(efek):                             # satu eksperimen dua kelompok  #<1>
    a = rng.normal(0, 1, size=(R, n))
    b = rng.normal(efek, 1, size=(R, n))
    return stats.ttest_ind(b, a, axis=1).pvalue

p_h0 = satu_studi(0.0)                              # H0 benar  #<2>
p_h1 = satu_studi(0.5)                              # efek nyata d = 0,5
for nama, p in [("H0 benar", p_h0), ("efek d=0,5", p_h1)]:
    print(f"{nama:<11} P(p<0,05) = {np.mean(p < 0.05):.3f}   "
          f"P(p<0,01) = {np.mean(p < 0.01):.3f}   median p = {np.median(p):.3f}")
print("kuantil p di bawah H0 (10%, 50%, 90%):", np.quantile(p_h0, [0.1, 0.5, 0.9]).round(3))  #<3>
