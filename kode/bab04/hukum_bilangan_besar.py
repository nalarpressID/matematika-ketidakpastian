import numpy as np

rng = np.random.default_rng(4)
mu = 3.5                                    # ekspektasi satu lemparan dadu
print("    n   P(|rerata - 3.5| > 0.1)   sd rerata   1.708/sqrt(n)")
for n in [10, 100, 1_000, 10_000]:
    rerata = rng.integers(1, 7, size=(2_000, n)).mean(axis=1)    #<1>
    print(f"{n:5d}   {np.mean(np.abs(rerata - mu) > 0.1):22.3f}"
          f"   {rerata.std():9.4f}   {np.sqrt(35 / 12) / np.sqrt(n):13.4f}")   #<2>
