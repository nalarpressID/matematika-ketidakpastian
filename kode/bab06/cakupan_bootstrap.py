import numpy as np

rng = np.random.default_rng(606)
median_benar = 4.0                                # populasi lognormal, median 4  #<1>

def interval_persentil(x, B=2000):
    idx = rng.integers(0, x.size, size=(B, x.size))
    return np.percentile(np.median(x[idx], axis=1), [2.5, 97.5])

print(f"{'n':>4}{'cakupan':>10}{'lebar rerata':>14}")
for n in [10, 20, 80, 320]:                       #<2>
    kena, lebar = 0, 0.0
    for _ in range(1000):
        x = rng.lognormal(np.log(median_benar), 0.8, size=n)
        lo, hi = interval_persentil(x)
        kena += lo <= median_benar <= hi
        lebar += hi - lo
    print(f"{n:4d}{kena / 1000:10.3f}{lebar / 1000:14.2f}")   #<3>
