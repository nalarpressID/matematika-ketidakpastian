import matplotlib
matplotlib.use("Agg")                            # tanpa layar, cukup simpan berkas
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(1)
x = rng.normal(0, 1, 500)
y = 2 * x + rng.normal(0, 1, 500)
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
ax[0].hist(x, bins=30); ax[0].set_title("histogram")
ax[1].scatter(x, y, s=5); ax[1].set_title("diagram pencar")
ax[2].boxplot([x, y]); ax[2].set_title("boxplot")
fig.tight_layout(); fig.savefig("contoh.png", dpi=150)
print("tersimpan: contoh.png")
