import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower

rng = np.random.default_rng(77)
d, R = 0.4, 10_000                                 # ukuran efek: 4 poin / sd 10  #<1>
analisis = TTestIndPower()
print(f"{'n/kelompok':>10}{'simulasi':>10}{'rumus':>8}")
for n in [25, 50, 100, 150, 200]:
    a = rng.normal(0, 1, size=(R, n))
    b = rng.normal(d, 1, size=(R, n))
    daya_sim = np.mean(stats.ttest_ind(b, a, axis=1).pvalue < 0.05)     #<2>
    daya_rumus = analisis.power(effect_size=d, nobs1=n, alpha=0.05)     #<3>
    print(f"{n:10d}{daya_sim:10.3f}{daya_rumus:8.3f}")

print("\nn per kelompok untuk daya 80% (alpha = 0,05):")              #<4>
for efek in [0.2, 0.4, 0.5, 0.8]:
    n80 = analisis.solve_power(effect_size=efek, power=0.8, alpha=0.05)
    print(f"  d = {efek:.1f}: {np.ceil(n80):.0f}")
