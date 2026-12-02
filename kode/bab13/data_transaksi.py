"""Data sintetis: transaksi dompet digital, sekitar 2% di antaranya penipuan."""
import numpy as np
import pandas as pd
from scipy.special import expit


def buat_data(n=20_000, seed=133, intersep=-6.3):
    rng = np.random.default_rng(seed)
    nominal = rng.lognormal(12, 1.0, n)                      # rupiah
    malam = rng.random(n) < 0.25                             # transaksi pukul 00-05
    baru = rng.random(n) < 0.15                              # perangkat baru
    jarak = rng.exponential(5, n)                            # km dari lokasi biasa
    eta = (intersep + 0.8 * (np.log(nominal) - 12) + 1.2 * malam + 2.0 * baru
           + 0.15 * jarak)
    tipu = rng.random(n) < expit(eta)
    return pd.DataFrame({"log_nominal": np.log(nominal).round(3), "malam": malam.astype(int),
                         "baru": baru.astype(int), "jarak": jarak.round(2),
                         "tipu": tipu.astype(int)})
