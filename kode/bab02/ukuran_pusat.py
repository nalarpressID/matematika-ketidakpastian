import numpy as np
from scipy import stats
from data_rumahtangga import buat_data

x = buat_data()["pengeluaran_kap"].to_numpy()

def ringkas(x, label):
    q1, q3 = np.percentile(x, [25, 75])
    mad = np.median(np.abs(x - np.median(x)))
    print(f"{label:<14}{x.mean():7.3f}{np.median(x):8.3f}"
          f"{stats.trim_mean(x, 0.1):9.3f}{x.std(ddof=1):7.3f}{q3 - q1:7.3f}{mad:7.3f}")  #<1>

print(f"{'':<14}{'rerata':>7}{'median':>8}{'trim10%':>9}"
      f"{'sd':>7}{'IQR':>7}{'MAD':>7}")
ringkas(x, "data asli")
x2 = np.append(x, 150.0)          # satu rumah tangga sangat kaya ikut tersurvei  #<2>
ringkas(x2, "+1 pencilan")
