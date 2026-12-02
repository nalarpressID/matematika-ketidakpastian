nilai = [72, 85, 64, 90, 78]                 # list: urutan nilai
mhs = {"nama": "Rina", "prodi": "Matematika Terapan", "semester": 3}   # dictionary

total = 0
for x in nilai:                              # perulangan
    total += x
rerata = total / len(nilai)


def kategori(skor, batas=75):                # fungsi dengan argumen bawaan
    return "di atas batas" if skor >= batas else "di bawah batas"


print(f"rerata = {rerata:.1f}; {mhs['nama']}: {kategori(rerata)}")
print([kategori(x) for x in nilai if x > 70])   # list comprehension
