"""Data sintetis jam belajar mingguan dan nilai ujian mahasiswa."""
import numpy as np
import pandas as pd


def buat_data(n=200, seed=88):
    rng = np.random.default_rng(seed)
    jam = rng.gamma(4, 2.0, n).clip(0.5, 30)                 # jam belajar per minggu
    sd = 4 + 0.6 * jam                                   # sebaran membesar dengan jam
    nilai = 48 + 2.6 * jam - 0.035 * jam**2 + rng.normal(0, sd)
    return pd.DataFrame({"jam": jam.round(1), "nilai": nilai.clip(0, 100).round(1)})
