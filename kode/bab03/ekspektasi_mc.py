import numpy as np

rng = np.random.default_rng(11)
n = 200_000
# perubahan harga harian (%) dua komoditas yang berkorelasi  #<1>
kov = np.array([[4.0, 2.4],
                [2.4, 9.0]])
X, Y = rng.multivariate_normal([0.1, 0.2], kov, size=n).T

print(f"E[X + Y]       simulasi {np.mean(X + Y):6.3f}   teori {0.1 + 0.2:6.3f}")  #<2>
print(f"Var(X + Y)     simulasi {np.var(X + Y):6.3f}   teori {4 + 9 + 2 * 2.4:6.3f}")
print(f"Var(X) + Var(Y)          {np.var(X) + np.var(Y):6.3f}   (salah bila X, Y berkorelasi)")
print(f"Cov(X, Y)      simulasi {np.cov(X, Y)[0, 1]:6.3f}   teori {2.4:6.3f}")
print(f"Var(X - Y)     simulasi {np.var(X - Y):6.3f}   teori {4 + 9 - 2 * 2.4:6.3f}")
# E[g(X)] != g(E[X])  #<3>
print(f"E[X^2] = {np.mean(X**2):.3f}, sedangkan (E[X])^2 = {np.mean(X)**2:.3f}")
