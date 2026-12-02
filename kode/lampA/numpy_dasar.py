import numpy as np

x = np.array([72, 85, 64, 90, 78])
print(x * 2, x - x.mean())                       # operasi elemen demi elemen
print(x.mean(), x.std(ddof=1).round(2), np.quantile(x, [0.25, 0.5, 0.75]))
print(x[x > 75], (x > 75).mean())                # indeks boolean; proporsi
A = np.arange(6).reshape(2, 3)                   # matriks 2 x 3
print(A + np.array([10, 20, 30]))                # broadcasting: tambah per kolom
print(A @ A.T)                                   # perkalian matriks
