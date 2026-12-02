import numpy as np

rng = np.random.default_rng(1)
N = 1_000_000                               # penduduk tiruan
prevalensi, sensitivitas, spesifisitas = 0.01, 0.95, 0.90   #<1>

sakit = rng.random(N) < prevalensi
positif = np.where(sakit, rng.random(N) < sensitivitas,     #<2>
                          rng.random(N) > spesifisitas)

print(f"P(positif)            simulasi {positif.mean():.4f}")
print(f"P(sakit | positif)    simulasi {sakit[positif].mean():.4f}")   #<3>
print(f"P(sehat | negatif)    simulasi {(~sakit[~positif]).mean():.4f}")

# aturan Bayes, tanpa simulasi  #<4>
p_pos = sensitivitas * prevalensi + (1 - spesifisitas) * (1 - prevalensi)
print(f"P(sakit | positif)    Bayes    {sensitivitas * prevalensi / p_pos:.4f}")
