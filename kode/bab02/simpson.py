import pandas as pd

# kelulusan tepat waktu di dua fakultas, dua program beasiswa (data rekaan)
data = pd.DataFrame({
    "fakultas": ["Sains", "Sains", "Sosial", "Sosial"],
    "program":  ["A", "B", "A", "B"],
    "mahasiswa": [100, 400, 400, 100],
    "lulus":     [ 30, 140, 280,  75],
})
per_fak = data.assign(persen=100 * data["lulus"] / data["mahasiswa"])   #<1>
print(per_fak.pivot(index="fakultas", columns="program", values="persen").round(1).to_string())
total = data.groupby("program")[["mahasiswa", "lulus"]].sum()            #<2>
print()
print((100 * total["lulus"] / total["mahasiswa"]).round(1).rename("persen gabungan").to_string())
