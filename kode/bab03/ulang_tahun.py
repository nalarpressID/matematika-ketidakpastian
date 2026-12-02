import numpy as np

rng = np.random.default_rng(7)

def peluang_eksak(k):
    # P(semua beda) = 365/365 * 364/365 * ... * (365-k+1)/365   #<1>
    return 1 - np.prod((365 - np.arange(k)) / 365)

def peluang_simulasi(k, ulang=20_000):
    hari = rng.integers(0, 365, size=(ulang, k))          #<2>
    hari.sort(axis=1)
    kembar = (np.diff(hari, axis=1) == 0).any(axis=1)     #<3>
    return kembar.mean()

print(" k   eksak   simulasi")
for k in [10, 23, 30, 50]:
    print(f"{k:2d}  {peluang_eksak(k):.4f}   {peluang_simulasi(k):.4f}")
