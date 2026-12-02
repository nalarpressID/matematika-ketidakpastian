"""Data sintetis kunjungan harian pasien ke 30 puskesmas selama 60 hari."""
import numpy as np
import pandas as pd


def buat_data(seed=101):
    rng = np.random.default_rng(seed)
    pk = pd.DataFrame({"puskesmas": np.arange(30),
                       "penduduk": rng.integers(15, 60, 30) * 1000,    # wilayah kerja
                       "desa": (rng.random(30) < 0.5).astype(int)})
    hari = pd.DataFrame({"hari": np.arange(60)})
    hari["senin"] = (hari.hari % 7 == 0).astype(int)
    hari["hujan"] = (rng.random(60) < 0.4).astype(int)
    df = pk.merge(hari, how="cross")
    mu = df.penduduk / 1000 * np.exp(-0.6 + 0.35 * df.senin + 0.25 * df.hujan - 0.3 * df.desa)
    lam = rng.gamma(shape=4, scale=mu / 4)      # heterogenitas harian -> overdispersi
    df["kunjungan"] = rng.poisson(lam)
    return df
