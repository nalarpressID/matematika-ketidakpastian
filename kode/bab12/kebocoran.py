import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(122)
X = rng.normal(size=(100, 2000))              # 2.000 "biomarker" acak murni  #<1>
y = rng.integers(0, 2, 100)              # label acak: tidak ada yang dapat diprediksi
kf = StratifiedKFold(5, shuffle=True, random_state=0)

# SALAH: pilih 20 fitur terbaik dengan SELURUH data, baru validasi silang  #<2>
X20 = SelectKBest(f_classif, k=20).fit_transform(X, y)
salah = cross_val_score(LogisticRegression(max_iter=1000), X20, y, cv=kf).mean()

# BENAR: pemilihan fitur dilakukan di dalam setiap lipatan (pipeline)  #<3>
pipa = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
benar = cross_val_score(pipa, X, y, cv=kf).mean()
print(f"akurasi CV, seleksi fitur sebelum CV : {salah:.3f}")
print(f"akurasi CV, seleksi fitur di dalam CV: {benar:.3f}")
print(f"akurasi tebakan acak                 : 0.500")
