import numpy as np

rng = np.random.default_rng(5)
sigma2, n, ulang = 4.0, 5, 200_000          # varians sebenarnya 4, sampel kecil  #<1>
x = rng.normal(10, np.sqrt(sigma2), size=(ulang, n))
penaksir = {
    "pembagi n-1 (s^2)": x.var(axis=1, ddof=1),
    "pembagi n":         x.var(axis=1, ddof=0),
    "pembagi n+1":       x.var(axis=1, ddof=0) * n / (n + 1),
}
print(f"{'penaksir':<19}{'rerata':>8}{'bias':>8}{'varians':>9}{'MSE':>8}")
for nama, t in penaksir.items():
    bias = t.mean() - sigma2                                     #<2>
    print(f"{nama:<19}{t.mean():8.3f}{bias:8.3f}{t.var():9.3f}{np.mean((t - sigma2)**2):8.3f}")  #<3>
