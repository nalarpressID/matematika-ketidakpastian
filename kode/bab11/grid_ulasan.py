import numpy as np
from scipy import stats

k, n = 9, 10                                        # 9 ulasan positif dari 10  #<1>
theta = np.linspace(0, 1, 2001)                     # grid nilai parameter  #<2>
d = theta[1] - theta[0]
lik = stats.binom.pmf(k, n, theta)                  # likelihood di setiap titik grid

prior = {"seragam": np.ones_like(theta),                                   #<3>
         "berbasis pengalaman": stats.beta.pdf(theta, 14, 6)}            # rerata 0,70
for nama, pr in prior.items():
    post = pr * lik
    post /= post.sum() * d                          # normalisasi: luas = 1  #<4>
    cdf = np.cumsum(post) * d
    rerata = np.sum(theta * post) * d
    lo, hi = theta[np.searchsorted(cdf, 0.025)], theta[np.searchsorted(cdf, 0.975)]
    p80 = 1 - cdf[np.searchsorted(theta, 0.8)]
    print(f"prior {nama:<20}: rerata posterior {rerata:.3f}, "
          f"interval kredibel 95% [{lo:.3f}, {hi:.3f}], P(theta > 0,8) = {p80:.3f}")  #<5>

se = np.sqrt(0.9 * 0.1 / n)
print(f"frequentist: MLE {k / n:.3f}, interval Wald 95% [{0.9 - 1.96 * se:.3f}, {0.9 + 1.96 * se:.3f}]")
