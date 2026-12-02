"""Data sintetis: survei 800 rumah tangga dengan pendapatan yang sering tidak diisi."""
import numpy as np
import pandas as pd
from scipy.special import expit


def buat_data(n=800, seed=137, lengkap=False):
    rng = np.random.default_rng(seed)
    pend = np.clip(np.round(rng.normal(10, 3, n)), 0, 18) + 0.0   # +0.0: hindari "-0"
    usia = np.round(rng.uniform(22, 65, n))
    kota = (rng.random(n) < 0.55).astype(int)
    logy = 0.5 + 0.10 * pend + 0.012 * usia + 0.30 * kota + rng.normal(0, 0.45, n)
    pengeluaran = np.exp(np.log(0.7) + 0.85 * logy + rng.normal(0, 0.2, n))  # sangat berkorelasi
    df = pd.DataFrame({"pendidikan": pend, "usia": usia, "kota": kota,
                       "pengeluaran": pengeluaran.round(2),
                       "pendapatan": np.exp(logy).round(2)})
    if lengkap:
        return df
    # yang berpengeluaran besar (berpendapatan tinggi) cenderung menolak menjawab: MAR terhadap pengeluaran
    h = rng.random(n) < expit(-0.9 + 1.8 * (np.log(pengeluaran) - np.log(pengeluaran).mean()))
    df.loc[h, "pendapatan"] = np.nan
    df.loc[rng.random(n) < 0.04, "pendidikan"] = np.nan                 # sedikit MCAR
    salah = rng.choice(np.flatnonzero(~h), 6, replace=False)  # salah satuan: rupiah penuh
    df.loc[salah, "pendapatan"] = (df.loc[salah, "pendapatan"] * 1e6).round(-3)
    return df
