import numpy as np

rng = np.random.default_rng(2024)
p, n = 0.42, 1000                           # dukungan sebenarnya, ukuran sampel  #<1>
p_topi = rng.binomial(n, p, size=100_000) / n        # 100.000 survei tiruan

se = np.sqrt(p * (1 - p) / n)                        #<2>
print(f"sd p_topi simulasi {p_topi.std():.4f}, rumus sqrt(p(1-p)/n) {se:.4f}")
print(f"margin of error 95%: +/- {1.96 * se * 100:.1f} poin persen")

moe = 1.96 * np.sqrt(p_topi * (1 - p_topi) / n)  # MoE yang dihitung setiap survei  #<3>
print(f"proporsi survei yang intervalnya memuat p: {np.mean(np.abs(p_topi - p) <= moe):.3f}")
print(f"P(survei memberi p_topi >= 0.45): {np.mean(p_topi >= 0.45):.4f}")

for target in [0.03, 0.02, 0.01]:             # ukuran sampel untuk MoE tertentu  #<4>
    print(f"MoE {target*100:.0f} poin -> n = {int(np.ceil(1.96**2 * 0.25 / target**2)):,}")
