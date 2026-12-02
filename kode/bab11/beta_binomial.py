import numpy as np
from scipy import stats

a, b = 14, 6                                        # prior Beta(14, 6)
ulasan = [1, 1, 0, 1, 1, 1, 1, 1, 1, 1]    # 1 = positif, diterima satu per satu  #<1>
for i, u in enumerate(ulasan, start=1):
    a, b = a + u, b + (1 - u)                       # pembaruan konjugat  #<2>
    if i in (1, 3, 5, 10):
        post = stats.beta(a, b)
        print(f"setelah {i:2d} ulasan: Beta({a}, {b}), rerata {post.mean():.3f}, "
              f"IK95% [{post.ppf(0.025):.3f}, {post.ppf(0.975):.3f}]")

post = stats.beta(a, b)                   # = hasil grid dengan prior pengalaman  #<3>
print(f"P(theta > 0,8) = {post.sf(0.8):.3f}")

rng = np.random.default_rng(11)      # prediktif posterior: 20 ulasan berikutnya  #<4>
th = post.rvs(size=100_000, random_state=rng)
y_baru = rng.binomial(20, th)
print(f"20 ulasan berikutnya: rerata positif {y_baru.mean():.2f}, "
      f"P(>= 18 positif) = {np.mean(y_baru >= 18):.3f}")
print(f"cek dengan beta-binomial: P(>= 18) = {stats.betabinom(20, a, b).sf(17):.3f}")
