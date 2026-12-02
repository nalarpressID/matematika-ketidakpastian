"""Data sintetis: produktivitas padi (kuintal/ha) 80 desa dengan 50 indikator."""
import numpy as np
import pandas as pd

BETA = np.zeros(50)
BETA[:6] = [2.0, -1.5, 1.2, 1.0, -0.8, 0.6]       # hanya 6 indikator yang berpengaruh


def buat_data(n=80, seed=121):
    rng = np.random.default_rng(seed)
    idx = np.arange(50)
    kov = 0.5 ** np.abs(idx[:, None] - idx[None, :])  # indikator bertetangga berkorelasi
    X = rng.multivariate_normal(np.zeros(50), kov, size=n) * 2 + 10
    y = 50 + (X - 10) @ BETA + rng.normal(0, 3, n)
    kolom = [f"x{j + 1:02d}" for j in range(50)]
    return pd.DataFrame(X.round(3), columns=kolom), pd.Series(y.round(2), name="panen")
