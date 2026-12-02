from data_rumahtangga import buat_data

df = buat_data()
print(df.shape)                      # (baris, kolom)  #<1>
print(df.head(4).T.to_string())   # 4 baris pertama, ditampilkan menyamping
print()
print(df.dtypes.to_string())        # tipe data tiap kolom  #<2>
print()
print(df["pendidikan_krt"].value_counts(sort=False).to_string())  #<3>
