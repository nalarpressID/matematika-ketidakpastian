import numpy as np

rng = np.random.default_rng(83)
n = 1000
kemampuan = rng.normal(70, 8, n)                  # kemampuan sebenarnya, tetap  #<1>
pre = kemampuan + rng.normal(0, 6, n)             # ujian awal = kemampuan + nasib
post = kemampuan + rng.normal(0, 6, n)          # ujian akhir: TANPA perlakuan apa pun

bawah = pre <= np.quantile(pre, 0.10)             # 10% terendah di ujian awal  #<2>
atas = pre >= np.quantile(pre, 0.90)
for nama, g in [("10% terbawah", bawah), ("10% teratas", atas)]:
    print(f"{nama:<13}: awal {pre[g].mean():5.1f} -> akhir {post[g].mean():5.1f} "
          f"(berubah {post[g].mean() - pre[g].mean():+.1f})")
b = np.polyfit(pre, post, 1)[0]                   #<3>
print(f"kemiringan regresi akhir ~ awal = {b:.3f}; rasio reliabilitas 8^2/(8^2+6^2) = {64 / 100:.2f}")
