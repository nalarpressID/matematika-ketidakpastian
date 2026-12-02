import numpy as np

rng = np.random.default_rng(120)
f = lambda x: np.sin(2 * np.pi * x)                  # fungsi sebenarnya  #<1>
x_latih = rng.uniform(0, 1, 20)
y_latih = f(x_latih) + rng.normal(0, 0.3, 20)
x_uji = rng.uniform(0, 1, 10_000)                 # data baru yang tidak dilihat model
y_uji = f(x_uji) + rng.normal(0, 0.3, 10_000)

print(f"{'derajat':>7}{'MSE latih':>11}{'MSE uji':>10}")
for d in [0, 1, 3, 5, 9, 12, 15]:
    X = np.vander(x_latih, d + 1)                     # kolom x^d, ..., x, 1  #<2>
    b, *_ = np.linalg.lstsq(X, y_latih, rcond=None)
    mse_latih = np.mean((X @ b - y_latih) ** 2)
    mse_uji = np.mean((np.vander(x_uji, d + 1) @ b - y_uji) ** 2)   #<3>
    print(f"{d:7d}{mse_latih:11.4f}{mse_uji:10.3f}")
print(f"galat tak tereduksi (sigma^2) = {0.3**2:.3f}")                #<4>
