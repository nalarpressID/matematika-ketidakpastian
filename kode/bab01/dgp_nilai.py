import numpy as np

rng = np.random.default_rng(2026)

def kelas(n=30):
    kemampuan = rng.normal(70, 8, n)       # sinyal: kemampuan tiap siswa  #<1>
    derau = rng.normal(0, 6, n)            # derau: kondisi hari ujian, soal, dsb.
    return kemampuan + derau               # nilai yang tercatat

a, b = kelas(), kelas()                    # dua kelas, metode SAMA  #<2>
print(f"rerata kelas A = {a.mean():.1f}, kelas B = {b.mean():.1f}, "
      f"selisih = {a.mean() - b.mean():.1f}")

# ulangi "semester" yang sama 10.000 kali  #<3>
selisih = np.array([kelas().mean() - kelas().mean() for _ in range(10_000)])
print(f"simpangan baku selisih  : {selisih.std():.2f}")
print(f"P(|selisih| >= 4 poin)  : {np.mean(np.abs(selisih) >= 4):.3f}")
print(f"P(|selisih| >= 2 poin)  : {np.mean(np.abs(selisih) >= 2):.3f}")
