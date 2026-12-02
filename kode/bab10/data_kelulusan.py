"""Data sintetis kelulusan tepat waktu mahasiswa S1."""
import numpy as np
import pandas as pd


def buat_data(n=800, seed=100):
    rng = np.random.default_rng(seed)
    ipk1 = np.clip(rng.normal(3.0, 0.45, n), 1.5, 4.0)          # IPK tahun pertama
    kerja = (rng.random(n) < 0.3).astype(int)                     # kerja paruh waktu
    beasiswa = (rng.random(n) < 0.25 + 0.2 * (ipk1 > 3.3)).astype(int)
    jarak = rng.gamma(2, 6, n)                               # jarak rumah-kampus (km)
    eta = -9.0 + 3.2 * ipk1 - 0.8 * kerja + 0.6 * beasiswa - 0.03 * jarak
    lulus = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return pd.DataFrame({"ipk1": ipk1.round(2), "kerja": kerja, "beasiswa": beasiswa,
                         "jarak": jarak.round(1), "lulus": lulus})
