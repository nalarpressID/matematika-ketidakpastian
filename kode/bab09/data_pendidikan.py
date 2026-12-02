"""Data sintetis nilai ujian nasional siswa SMA (skala 0-100)."""
import numpy as np
import pandas as pd


def buat_data(n=1200, seed=93):
    rng = np.random.default_rng(seed)
    sekolah = rng.choice(["negeri", "swasta", "madrasah"], size=n, p=[0.5, 0.3, 0.2])
    ses = rng.normal(0, 1, n) + 0.3 * (sekolah == "swasta")    # indeks sosial-ekonomi
    les = (rng.random(n) < 1 / (1 + np.exp(-(-0.4 + 1.1 * ses)))).astype(int)
    jam = np.clip(rng.normal(8 + 1.0 * ses, 3, n), 0, None)      # jam belajar mandiri
    efek_sek = pd.Series({"negeri": 0.0, "swasta": 1.5, "madrasah": -1.0})[sekolah].to_numpy()
    nilai = (62 + 3.0 * les + 0.9 * jam + 4.0 * ses - 1.5 * les * ses
             + efek_sek + rng.normal(0, 7, n))
    return pd.DataFrame({"sekolah": sekolah, "ses": ses.round(3), "les": les,
                         "jam": jam.round(1), "nilai": nilai.clip(0, 100).round(1)})
