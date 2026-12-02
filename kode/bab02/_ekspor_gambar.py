"""Bangkitkan berkas .dat untuk gambar Bab 2 (jalankan dari folder kode/bab02)."""
import pathlib, numpy as np
from scipy import stats
from data_rumahtangga import buat_data
OUT = pathlib.Path(__file__).resolve().parents[2] / "gambar/bab02"; OUT.mkdir(parents=True, exist_ok=True)
df = buat_data(); x = df["pengeluaran_kap"].to_numpy()

def hist(nama, lebar):
    tepi = np.arange(0, 8 + lebar, lebar)
    h, _ = np.histogram(x, bins=tepi, density=True)
    with open(OUT / nama, "w") as f:
        f.write("x y\n")
        for a, b in zip(tepi[:-1], h): f.write(f"{a:.3f} {b:.5f}\n")
        f.write(f"{tepi[-1]:.3f} 0\n")
hist("hist-sempit.dat", 0.1); hist("hist-lebar.dat", 0.25)
kde = stats.gaussian_kde(x)
g = np.linspace(0, 8, 300)
np.savetxt(OUT / "kde.dat", np.c_[g, kde(g)], fmt="%.4f", header="x y", comments="")
xs = np.sort(x); F = np.arange(1, len(xs) + 1) / len(xs)
np.savetxt(OUT / "ecdf.dat", np.c_[xs, F], fmt="%.4f", header="x F", comments="")
with open(OUT / "pusat.tex", "w") as f:
    f.write(f"\\def\\reratadata{{{x.mean():.3f}}}\\def\\mediandata{{{np.median(x):.3f}}}\n")

# boxplot per wilayah (kumis 1,5 IQR)
with open(OUT / "boxplot.tex", "w") as f:
    for w in ["Jawa", "Kalimantan", "Sumatra", "Sulawesi", "Timur"]:
        v = df.loc[df.wilayah == w, "pengeluaran_kap"].to_numpy()
        q1, med, q3 = np.percentile(v, [25, 50, 75]); iqr = q3 - q1
        lo = v[v >= q1 - 1.5 * iqr].min(); hi = v[v <= q3 + 1.5 * iqr].max()
        pc = v[(v < lo) | (v > hi)]
        f.write(f"\\addplot+[boxplot prepared={{median={med:.3f},lower quartile={q1:.3f},"
                f"upper quartile={q3:.3f},lower whisker={lo:.3f},upper whisker={hi:.3f}}},"
                f"sfBiru,fill=sfBiru!15,mark=*,mark size=0.8pt,mark options={{sfOranye}}] "
                f"table[row sep=\\\\,y index=0] {{" + " ".join(f"{p:.3f}\\\\" for p in pc) + "};\n")

# empat pola hubungan (sama persis dengan hubungan.py)
rng = np.random.default_rng(3); n = 200
u = rng.uniform(-2, 2, n)
ys = [0.8 * u + rng.normal(0, 0.6, n), np.exp(1.2 * u) + rng.normal(0, 0.3, n),
      u**2 + rng.normal(0, 0.3, n), rng.normal(0, 1, n)]
ys[3][np.argmax(u)] = 25.0
np.savetxt(OUT / "hubungan.dat", np.c_[u, *ys], fmt="%.4f", header="x y1 y2 y3 y4", comments="")
print("ok")
