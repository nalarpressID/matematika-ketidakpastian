"""Data sintetis survei rumah tangga (untuk Bab 2). Bukan data resmi.

Pengeluaran per kapita dibangkitkan lognormal dan bergantung pada wilayah,
status perkotaan, dan pendidikan kepala rumah tangga (KRT).
"""
import numpy as np
import pandas as pd


def buat_data(n=2000, seed=2):
    rng = np.random.default_rng(seed)
    wilayah = rng.choice(["Sumatra", "Jawa", "Kalimantan", "Sulawesi", "Timur"],
                         n, p=[0.22, 0.45, 0.10, 0.12, 0.11])
    kota = rng.random(n) < np.where(wilayah == "Jawa", 0.65, 0.45)
    p_kota, p_desa = [0.18, 0.20, 0.38, 0.24], [0.42, 0.25, 0.27, 0.06]
    pendidikan = np.where(kota, rng.choice(["SD", "SMP", "SMA", "PT"], n, p=p_kota),
                          rng.choice(["SD", "SMP", "SMA", "PT"], n, p=p_desa))
    efek_w = pd.Series({"Sumatra": 0.0, "Jawa": 0.05, "Kalimantan": 0.10,
                        "Sulawesi": -0.05, "Timur": -0.20})[wilayah].to_numpy()
    efek_p = pd.Series({"SD": -0.25, "SMP": -0.10, "SMA": 0.05, "PT": 0.45})[pendidikan].to_numpy()
    log_kap = 0.25 + efek_w + efek_p + 0.25 * kota + rng.normal(0, 0.45, n)
    anggota = 1 + rng.poisson(2.6, n)
    df = pd.DataFrame({
        "wilayah": wilayah,
        "kota": np.where(kota, "kota", "desa"),
        "pendidikan_krt": pd.Categorical(pendidikan, ["SD", "SMP", "SMA", "PT"], ordered=True),
        "anggota": anggota,
        "pengeluaran_kap": np.round(np.exp(log_kap), 3),   # juta Rp/orang/bulan
    })
    df["pengeluaran_rt"] = np.round(df["pengeluaran_kap"] * df["anggota"], 3)
    df["luas_rumah"] = np.round(np.exp(3.6 + 0.5 * log_kap + rng.normal(0, 0.35, n)))
    return df
