import numpy as np
from scipy import stats

rng = np.random.default_rng(13)
R = 4_000                                    # 4.000 studi, TIDAK ada efek nyata  #<1>

def signifikan(a, b):
    return stats.ttest_ind(a, b).pvalue < 0.05

def studi_jujur():
    return signifikan(rng.normal(size=20), rng.normal(size=20))

def studi_lentur():                                                  #<2>
    z = rng.normal(size=(2, 30, 2))              # 2 kelompok x 30 orang x 2 komponen
    y1 = z[..., 0]                               # ukuran hasil pertama
    y2 = 0.5 * z[..., 0] + np.sqrt(0.75) * z[..., 1]   # ukuran kedua, korelasi 0,5
    for n in (20, 30):                     # (i) tambah 10 orang bila belum signifikan
        for y in (y1, y2, (y1 + y2) / 2):        # (ii) tiga pilihan ukuran hasil
            a, b = y[0, :n], y[1, :n]
            if signifikan(a, b):
                return True
            if signifikan(a[np.abs(a) < 2], b[np.abs(b) < 2]):  # (iii) buang "pencilan"
                return True
    return False

jujur = np.mean([studi_jujur() for _ in range(R)])
lentur = np.mean([studi_lentur() for _ in range(R)])
print(f"positif palsu, satu analisis yang ditetapkan dulu: {jujur:.3f}")
print(f"positif palsu, analisis yang 'lentur'            : {lentur:.3f}")   #<3>
