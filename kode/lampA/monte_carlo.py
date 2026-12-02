import time
import numpy as np

rng = np.random.default_rng(2026)                # satu generator, benih tetap
print(rng.normal(70, 10, 3).round(2), rng.choice(["A", "B", "C"], 5), rng.permutation(5))

# P(jumlah dua dadu >= 10), cara perulangan dan cara vektor
R = 1_000_000
t0 = time.perf_counter()
hit = 0
for _ in range(R):
    if rng.integers(1, 7) + rng.integers(1, 7) >= 10:
        hit += 1
t1 = time.perf_counter()
d = rng.integers(1, 7, size=(R, 2))              # R x 2 lemparan sekaligus
p = np.mean(d.sum(axis=1) >= 10)
t2 = time.perf_counter()
print(f"perulangan: {hit / R:.4f}   vektor: {p:.4f}   eksak: {6 / 36:.4f}")
print("cara vektor lebih dari 10 kali lebih cepat:", (t1 - t0) / (t2 - t1) > 10)
