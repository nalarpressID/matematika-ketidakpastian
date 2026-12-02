import numpy as np

rng = np.random.default_rng(6)
mu, sigma, n = 2.0, 6.0, 10                  # efek kecil, data berderau  #<1>
xbar = rng.normal(mu, sigma, size=(200_000, n)).mean(axis=1)
print("   c     bias^2   varians      MSE")
for c in [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]:
    t = c * xbar                                                 #<2>
    print(f"{c:4.1f}  {(t.mean() - mu)**2:9.3f}{t.var():10.3f}{np.mean((t - mu)**2):9.3f}")
c_opt = mu**2 / (mu**2 + sigma**2 / n)                           #<3>
print(f"c optimal (teori) = {c_opt:.3f}")
