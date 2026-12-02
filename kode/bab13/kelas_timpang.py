import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from data_transaksi import buat_data

latih, uji = buat_data(seed=133), buat_data(seed=134)
fitur = ["log_nominal", "malam", "baru", "jarak"]
model = LogisticRegression(max_iter=1000).fit(latih[fitur], latih["tipu"])
p = model.predict_proba(uji[fitur])[:, 1]
y = uji["tipu"].to_numpy()
print(f"proporsi penipuan di data uji: {y.mean():.3f}")
print(f"akurasi bila SEMUA ditebak 'aman': {1 - y.mean():.3f}")                  #<1>


def laporan(y, p, ambang):
    tn, fp, fn, tp = confusion_matrix(y, p >= ambang, labels=[0, 1]).ravel()   #<2>
    akurasi = (tp + tn) / len(y)
    presisi = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn)
    return akurasi, presisi, recall, tp, fp, fn


print(f"\n{'ambang':>7}{'akurasi':>9}{'presisi':>9}{'recall':>8}"
      f"{'TP':>6}{'FP':>6}{'FN':>6}")
for ambang in [0.5, 0.2, 0.1, 0.05]:                                            #<3>
    a, pr, r, tp, fp, fn = laporan(y, p, ambang)
    print(f"{ambang:7.2f}{a:9.3f}{pr:9.3f}{r:8.3f}{tp:6d}{fp:6d}{fn:6d}")
print(f"AUC: {roc_auc_score(y, p):.3f}")

geser = buat_data(seed=135, intersep=-4.3)                                     #<4>
pg = model.predict_proba(geser[fitur])[:, 1]
a, pr, r, *_ = laporan(geser["tipu"].to_numpy(), pg, 0.1)
print(f"\nsetelah prevalensi naik ke {geser['tipu'].mean():.3f} (ambang 0,1): "
      f"presisi {pr:.3f}, recall {r:.3f}, AUC {roc_auc_score(geser['tipu'], pg):.3f}")
