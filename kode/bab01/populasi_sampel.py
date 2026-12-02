import numpy as np

rng = np.random.default_rng(11)
# populasi buatan: pengeluaran bulanan 200.000 rumah tangga (juta rupiah)  #<1>
populasi = rng.lognormal(mean=1.3, sigma=0.55, size=200_000)
mu = populasi.mean()                       # parameter: biasanya TIDAK diketahui
print(f"rerata populasi (parameter) mu = {mu:.3f}")

print("   n   rerata 5 sampel berbeda              sebaran (sd) dari 2000 sampel")
for n in [10, 100, 1000]:
    lima = [rng.choice(populasi, n).mean() for _ in range(5)]          #<2>
    sd = np.std([rng.choice(populasi, n).mean() for _ in range(2000)])  #<3>
    print(f"{n:4d}   " + "  ".join(f"{m:.3f}" for m in lima) + f"   {sd:.3f}")
