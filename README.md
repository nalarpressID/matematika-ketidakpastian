# Matematika Ketidakpastian: Kode Pendamping Buku

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750650.svg)](https://doi.org/10.5281/zenodo.24750650)
[![Lisensi: MIT](https://img.shields.io/badge/Lisensi-MIT-blue.svg)](LICENSE)

Kode Python dan notebook pendamping untuk buku

> **Matematika Ketidakpastian: Dari Probabilitas ke Inferensi dan Pemodelan Statistik**
> Dr. Yuslenita Muda, S.Si., M.Sc. dan Ari Pani Desvina, S.Si., M.Sc.
> Nalar Press Indonesia, 2026.

Setiap program di repositori ini sama dengan listing yang tercetak di buku, dan
setiap keluarannya sama persis dengan kotak *keluaran* di bawah listing tersebut.
Semua bilangan acak memakai `np.random.default_rng(seed)` dengan benih tetap,
sehingga hasilnya dapat diulang di komputer mana pun dengan versi pustaka yang sama.

## Isi repositori

| Folder | Isi |
|---|---|
| `kode/bab01` … `kode/bab13` | Program per bab, satu berkas per listing di buku |
| `kode/lampA` | Program Lampiran A (Python Minimal untuk Statistika) |
| `notebook/` | Satu notebook pendamping per bab, siap dibuka di Google Colab |
| `alat/` | Pemeriksa keluaran dan salinan keluaran yang tercetak di buku |

Berkas `data_*.py` adalah modul pembangkit data sintetis yang dipakai bersama
oleh beberapa program dalam satu bab. Berkas `_ekspor_gambar.py` membangkitkan
data untuk gambar di buku dan tidak perlu dijalankan untuk mengikuti isi bab.

## Cara memakai

### Jalur cepat: Google Colab
Klik tautan **buka di Colab** pada bab yang sedang dibaca di bagian
[Daftar program](#daftar-program), atau unggah berkas dari folder `notebook/` ke
[colab.research.google.com](https://colab.research.google.com).
Jalankan sel dari atas ke bawah (**Runtime → Run all**).

### Di komputer sendiri
Diperlukan Python 3.11 atau lebih baru (keluaran di buku dihasilkan dengan Python 3.13).

```bash
git clone https://github.com/nalarpressID/matematika-ketidakpastian.git
cd matematika-ketidakpastian
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r kode/requirements.txt
```

Jalankan program dari folder babnya, seperti petunjuk di buku:

```bash
cd kode/bab01
python dgp_nilai.py
```

`kode/requirements.txt` mengunci versi pustaka yang dipakai saat keluaran di buku
dihasilkan (NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2,
Seaborn 0.13.2, statsmodels 0.15.0, scikit-learn 1.9.1). Versi yang lebih baru
biasanya bekerja, tetapi angka desimal terakhir dapat sedikit berbeda.
`requirements.txt` di folder akar menambahkan Jupyter untuk membuka notebook secara lokal.

### Memeriksa bahwa keluaran sama dengan buku

```bash
python alat/periksa_keluaran.py          # semua bab dan Lampiran A
python alat/periksa_keluaran.py 5 A      # hanya Bab 5 dan Lampiran A
```

Pemeriksa menjalankan setiap listing dan membandingkannya baris demi baris dengan
keluaran yang tercetak di buku (`alat/keluaran_buku/`).

## Daftar program

**Bab 1: Berpikir Statistis dan Proses Pembangkitan Data** (`kode/bab01/`, notebook [`bab01.ipynb`](notebook/bab01.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab01.ipynb))

- [`dgp_nilai.py`](kode/bab01/dgp_nilai.py): Dua kelas dari proses yang sama, diulang 10.000 kali
- [`populasi_sampel.py`](kode/bab01/populasi_sampel.py): Mengambil sampel berulang dari populasi buatan
- [`bias_seleksi.py`](kode/bab01/bias_seleksi.py): Sampel acak sederhana dibandingkan dengan survei daring
- [`kasus_kelas.py`](kode/bab01/kasus_kelas.py): Peringkat delapan kelas yang sebenarnya setara

**Bab 2: Statistik Deskriptif dan Eksplorasi Data** (`kode/bab02/`, notebook [`bab02.ipynb`](notebook/bab02.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab02.ipynb))

- [`data_rumahtangga.py`](kode/bab02/data_rumahtangga.py): Pembangkit data survei rumah tangga sintetis
- [`kenali_data.py`](kode/bab02/kenali_data.py): Mengenali struktur data dengan pandas
- [`ukuran_pusat.py`](kode/bab02/ukuran_pusat.py): Ukuran pemusatan dan sebaran, sebelum dan sesudah satu pencilan
- [`bentuk_distribusi.py`](kode/bab02/bentuk_distribusi.py): Kuantil, kemencengan, kurtosis, dan ECDF
- [`hubungan.py`](kode/bab02/hubungan.py): Korelasi Pearson dan Spearman pada empat pola
- [`kasus_rumahtangga.py`](kode/bab02/kasus_rumahtangga.py): Ringkasan per kelompok dan tabel silang
- [`simpson.py`](kode/bab02/simpson.py): Paradoks Simpson pada kelulusan tepat waktu

**Bab 3: Probabilitas, Variabel Acak, dan Ekspektasi** (`kode/bab03/`, notebook [`bab03.ipynb`](notebook/bab03.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab03.ipynb))

- [`tes_diagnostik.py`](kode/bab03/tes_diagnostik.py): Peluang sakit bila tes positif, dengan simulasi dan aturan Bayes
- [`ulang_tahun.py`](kode/bab03/ulang_tahun.py): Masalah hari ulang tahun: eksak dan simulasi
- [`distribusi.py`](kode/bab03/distribusi.py): Empat distribusi: teori dan simulasi
- [`ekspektasi_mc.py`](kode/bab03/ekspektasi_mc.py): Aturan ekspektasi dan varians, diperiksa dengan Monte Carlo
- [`kasus_antrean.py`](kode/bab03/kasus_antrean.py): Kedatangan pasien: simulasi proses Poisson

**Bab 4: Distribusi Sampling dan Teorema Limit Pusat** (`kode/bab04/`, notebook [`bab04.ipynb`](notebook/bab04.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab04.ipynb))

- [`galton.py`](kode/bab04/galton.py): Papan Galton: jumlah pantulan acak
- [`hukum_bilangan_besar.py`](kode/bab04/hukum_bilangan_besar.py): Hukum bilangan besar pada lemparan dadu
- [`clt_menceng.py`](kode/bab04/clt_menceng.py): Rerata sampel dari distribusi eksponensial
- [`ekor_berat.py`](kode/bab04/ekor_berat.py): Rerata berjalan dari distribusi berekor berat
- [`kasus_survei.py`](kode/bab04/kasus_survei.py): Distribusi sampling proporsi dan margin of error

**Bab 5: Estimasi Parameter dan Maximum Likelihood** (`kode/bab05/`, notebook [`bab05.ipynb`](notebook/bab05.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab05.ipynb))

- [`estimator_varians.py`](kode/bab05/estimator_varians.py): Bias, varians, dan MSE tiga penaksir varians
- [`penyusutan.py`](kode/bab05/penyusutan.py): Penyusutan rerata: bias berkurang, varians bertambah
- [`likelihood_poisson.py`](kode/bab05/likelihood_poisson.py): Log-likelihood Poisson dan kelengkungannya
- [`mle_numerik.py`](kode/bab05/mle_numerik.py): MLE distribusi gamma dengan optimasi numerik
- [`kasus_lama_rawat.py`](kode/bab05/kasus_lama_rawat.py): Tiga model lama rawat inap dan peluang rawat lebih dari seminggu

**Bab 6: Interval Ketidakpastian dan Bootstrap** (`kode/bab06/`, notebook [`bab06.ipynb`](notebook/bab06.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab06.ipynb))

- [`cakupan_interval.py`](kode/bab06/cakupan_interval.py): Seratus interval kepercayaan dan tingkat cakupannya
- [`bootstrap_median.py`](kode/bab06/bootstrap_median.py): Bootstrap median dari nol dengan NumPy
- [`cakupan_bootstrap.py`](kode/bab06/cakupan_bootstrap.py): Tingkat cakupan interval persentil bootstrap untuk median
- [`kasus_umkm.py`](kode/bab06/kasus_umkm.py): Bootstrap untuk selisih median dan rasio, dengan NumPy dan SciPy
- [`bootstrap_gagal.py`](kode/bab06/bootstrap_gagal.py): Bootstrap yang gagal: maksimum sampel

**Bab 7: Pengujian Hipotesis, p-value, dan Uji Permutasi** (`kode/bab07/`, notebook [`bab07.ipynb`](notebook/bab07.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab07.ipynb))

- [`permutasi.py`](kode/bab07/permutasi.py): Uji permutasi dua kelompok dari nol
- [`sebaran_p.py`](kode/bab07/sebaran_p.py): Sebaran $p$-value ketika $H_0$ benar dan ketika ada efek
- [`daya.py`](kode/bab07/daya.py): Daya uji dengan simulasi dan dengan \py{statsmodels}
- [`kasus_belajar.py`](kode/bab07/kasus_belajar.py): Analisis lengkap eksperimen metode belajar
- [`pengujian_berganda.py`](kode/bab07/pengujian_berganda.py): Bonferroni dan Benjamini--Hochberg pada 1.000 uji
- [`p_hacking.py`](kode/bab07/p_hacking.py): Simulasi $p$-hacking: positif palsu dari analisis yang lentur

**Bab 8: Regresi Linear sebagai Pemodelan Bersyarat** (`kode/bab08/`, notebook [`bab08.ipynb`](notebook/bab08.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab08.ipynb))

- [`ols_dari_nol.py`](kode/bab08/ols_dari_nol.py): Regresi linear sederhana dari nol
- [`sebaran_koefisien.py`](kode/bab08/sebaran_koefisien.py): Sebaran sampling taksiran kemiringan
- [`kasus_jam_belajar.py`](kode/bab08/kasus_jam_belajar.py): Regresi jam belajar dengan \py{statsmodels}: diagnostik, galat baku robust, dan prediksi
- [`pencilan_berpengaruh.py`](kode/bab08/pencilan_berpengaruh.py): Satu titik berpengaruh mengubah kesimpulan
- [`regresi_ke_rerata.py`](kode/bab08/regresi_ke_rerata.py): Regresi ke rerata tanpa perlakuan apa pun

**Bab 9: Regresi Berganda, Interaksi, dan Jebakan Kausalitas** (`kode/bab09/`, notebook [`bab09.ipynb`](notebook/bab09.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab09.ipynb))

- [`les_konfonder.py`](kode/bab09/les_konfonder.py): Konfonder: kemampuan awal memengaruhi les dan nilai
- [`tiga_dag.py`](kode/bab09/tiga_dag.py): Mengendalikan konfonder, mediator, dan collider
- [`ols_matriks.py`](kode/bab09/ols_matriks.py): OLS berganda dengan aljabar matriks
- [`kasus_pendidikan.py`](kode/bab09/kasus_pendidikan.py): Efek les: model bertahap, interaksi, dan VIF

**Bab 10: Generalized Linear Models** (`kode/bab10/`, notebook [`bab10.ipynb`](notebook/bab10.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab10.ipynb))

- [`lpm_vs_logit.py`](kode/bab10/lpm_vs_logit.py): Model peluang linear dibandingkan dengan regresi logistik
- [`irls.py`](kode/bab10/irls.py): IRLS dari nol untuk regresi logistik
- [`kasus_kelulusan.py`](kode/bab10/kasus_kelulusan.py): Regresi logistik kelulusan: rasio odds, uji rasio likelihood, peluang, dan efek marginal
- [`kasus_kunjungan.py`](kode/bab10/kasus_kunjungan.py): Regresi Poisson dan binomial negatif dengan offset
- [`overdispersi.py`](kode/bab10/overdispersi.py): Cakupan interval Poisson pada data overdispersi

**Bab 11: Pengantar Inferensi Bayesian Komputasional** (`kode/bab11/`, notebook [`bab11.ipynb`](notebook/bab11.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab11.ipynb))

- [`grid_ulasan.py`](kode/bab11/grid_ulasan.py): Posterior peluang ulasan positif dengan pendekatan grid
- [`beta_binomial.py`](kode/bab11/beta_binomial.py): Pembaruan konjugat Beta--Binomial dan distribusi prediktif posterior
- [`metropolis.py`](kode/bab11/metropolis.py): Algoritma Metropolis dari nol untuk laju Poisson
- [`kasus_ab.py`](kode/bab11/kasus_ab.py): Uji A/B Bayesian dengan sampel posterior
- [`konvergensi.py`](kode/bab11/konvergensi.py): Diagnostik rantai: ukuran langkah, ESS, dan $\topi R$

**Bab 12: Regularisasi, Validasi Silang, dan Generalisasi** (`kode/bab12/`, notebook [`bab12.ipynb`](notebook/bab12.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab12.ipynb))

- [`overfitting_polinom.py`](kode/bab12/overfitting_polinom.py): Galat latih dan galat uji polinom berbagai derajat
- [`jalur_koefisien.py`](kode/bab12/jalur_koefisien.py): Koefisien OLS, Ridge, dan Lasso pada 50 indikator
- [`validasi_silang.py`](kode/bab12/validasi_silang.py): Validasi silang 5-fold dari nol untuk memilih $\alpha$ Ridge
- [`kasus_panen.py`](kode/bab12/kasus_panen.py): Membandingkan OLS, Ridge, dan Lasso untuk prediksi panen
- [`kebocoran.py`](kode/bab12/kebocoran.py): Kebocoran melalui seleksi fitur sebelum validasi silang

**Bab 13: Data Dunia Nyata yang Tidak Ideal** (`kode/bab13/`, notebook [`bab13.ipynb`](notebook/bab13.ipynb), [buka di Colab](https://colab.research.google.com/github/nalarpressID/matematika-ketidakpastian/blob/main/notebook/bab13.ipynb))

- [`mekanisme_hilang.py`](kode/bab13/mekanisme_hilang.py): Tiga mekanisme data hilang dan biasnya
- [`imputasi_berganda.py`](kode/bab13/imputasi_berganda.py): Cakupan interval setelah imputasi tunggal dan berganda (MAR)
- [`pencilan_huber.py`](kode/bab13/pencilan_huber.py): OLS dan regresi robust di bawah kontaminasi
- [`kasus_survei.py`](kode/bab13/kasus_survei.py): Pembersihan, imputasi berganda, dan aturan Rubin pada data survei
- [`kelas_timpang.py`](kode/bab13/kelas_timpang.py): Akurasi, presisi, dan recall pada kelas tidak seimbang
- [`pergeseran.py`](kode/bab13/pergeseran.py): Galat prediksi ketika sebaran prediktor bergeser

**Lampiran A: Python Minimal untuk Statistika** (`kode/lampA/`)

- [`dasar.py`](kode/lampA/dasar.py): Variabel, list, dictionary, perulangan, dan fungsi
- [`numpy_dasar.py`](kode/lampA/numpy_dasar.py): Operasi dasar array, indeks boolean, dan broadcasting
- [`monte_carlo.py`](kode/lampA/monte_carlo.py): Pembangkit acak, perulangan versus vektorisasi
- [`pandas_dasar.py`](kode/lampA/pandas_dasar.py): DataFrame, nilai hilang, seleksi, dan pengelompokan
- [`grafik.py`](kode/lampA/grafik.py): Histogram, diagram pencar, dan boxplot

## Lisensi

Kode dan notebook di repositori ini dirilis dengan [Lisensi MIT](LICENSE): boleh
dipakai, diubah, dan disebarkan, termasuk untuk mengajar, dengan mencantumkan
pemberitahuan hak cipta.

Lisensi ini **hanya berlaku untuk kode dan notebook**. Teks, gambar, dan tata
letak buku *Matematika Ketidakpastian* dilindungi hak cipta penuh oleh para
penulis dan penerbit, dan tidak termasuk dalam repositori ini.

## Mengutip

Bila kode ini membantu pengajaran atau penelitian Anda, mohon kutip bukunya:

```bibtex
@book{muda2026ketidakpastian,
  author    = {Muda, Yuslenita and Desvina, Ari Pani},
  title     = {Matematika Ketidakpastian: Dari Probabilitas ke Inferensi dan Pemodelan Statistik},
  publisher = {Nalar Press Indonesia},
  year      = {2026}
}
```

Untuk merujuk kodenya secara khusus, gunakan DOI arsip Zenodo:

```bibtex
@software{muda2026ketidakpastian_kode,
  author    = {Muda, Yuslenita and Desvina, Ari Pani},
  title     = {Matematika Ketidakpastian: Kode Pendamping Buku},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24750650},
  url       = {https://doi.org/10.5281/zenodo.24750650}
}
```

## Melaporkan kesalahan

Temukan program yang gagal berjalan atau keluaran yang berbeda dari buku?
Silakan buka *Issue* di repositori ini dengan menyebutkan bab, nama berkas,
versi Python, dan keluaran `pip freeze`.
