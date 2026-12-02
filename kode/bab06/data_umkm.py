"""Data sintetis pendapatan bulanan pelaku UMKM (juta rupiah)."""
import numpy as np
import pandas as pd


def buat_data(n=80, seed=8):
    rng = np.random.default_rng(seed)
    daring = rng.random(n) < 0.45                       # berjualan daring?
    omzet = rng.lognormal(np.log(18) + 0.25 * daring, 0.75, n)
    margin = np.clip(rng.normal(0.22 - 0.03 * daring, 0.07, n), 0.02, 0.6)
    laba = omzet * margin
    return pd.DataFrame({"omzet": omzet.round(2), "laba": laba.round(2),
                         "daring": daring})
