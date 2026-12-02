import pandas as pd
from data_rumahtangga import buat_data

df = buat_data()
ring = (df.groupby("wilayah")["pengeluaran_kap"]
          .agg(n="size", rerata="mean", median="median",
               q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75))
          .round(2).sort_values("median", ascending=False))     #<1>
print(ring.to_string())
print()
tab = pd.crosstab(df["pendidikan_krt"], df["kota"], normalize="columns")  #<2>
print((100 * tab).round(1).to_string())
print()
print(df.groupby(["kota", "pendidikan_krt"], observed=True)["pengeluaran_kap"]
        .median().unstack().round(2).to_string())               #<3>
