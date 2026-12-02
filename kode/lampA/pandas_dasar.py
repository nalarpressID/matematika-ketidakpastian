import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
df = pd.DataFrame({"wilayah": rng.choice(["kota", "desa"], 8),
                   "usia": rng.integers(20, 60, 8),
                   "pendapatan": rng.lognormal(1.8, 0.5, 8).round(2)})
df.loc[[2, 5], "pendapatan"] = np.nan                       # dua nilai hilang
print(df.head(4))
print(df.isna().sum().to_dict())
print(df[df["usia"] >= 40][["wilayah", "pendapatan"]])      # pilih baris dan kolom
print(df.groupby("wilayah")["pendapatan"].agg(["count", "mean", "median"]).round(2))
