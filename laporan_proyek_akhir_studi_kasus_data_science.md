LAPORAN PROYEK AKHIR STUDI KASUS DATA SCIENCE
DIF61125 – MATA KULIAH PENGANTAR DATA SCIENCE

Disusun oleh:
Nama  : Thaariq Salam
NIM   : 2511532022
Kelas : B

PROGRAM STUDI S1 INFORMATIKA
DEPARTEMEN INFORMATIKA
FAKULTAS TEKNOLOGI INFORMASI
UNIVERSITAS ANDALAS
2026

# ====================================================================
IDENTITAS MAHASISWA DAN DATASET

| Informasi | Isian mahasiswa |
| Nama | Thaariq Salam |
| NIM | 2511532022 |
| Kelas | B |
| Judul proyek | Analisis Eksploratif dan Pemahaman Risiko Kredit pada Dataset German Credit Data |
| Tema/bidang | Credit Risk Prediction |
| Nama dataset | german_credit_data |
| Platform/sumber dataset | Kaggle |
| URL dataset | https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk/data |
| Pemilik/penerbit dataset | Leonardo Ferreira |
| Lisensi/ketentuan penggunaan | CC0: Public Domain |
| Tanggal akses | 27 November 2026 |

# ====================================================================
RINGKASAN EKSEKUTIF

Ringkasan:
Penilaian risiko kredit merupakan proses penting bagi lembaga keuangan untuk membedakan calon peminjam dengan profil risiko baik (good) dan berisiko gagal bayar (bad). Proyek ini mengkaji dataset publik `german_credit_data` dari Kaggle yang memuat 1.000 observasi awal dan 11 kolom, mencakup informasi demografis (`Age`, `Sex`, `Job`, `Housing`), kondisi rekening (`Saving accounts`, `Checking account`), detail pinjaman (`Credit amount`, `Duration`, `Purpose`), indeks `Unnamed: 0`, serta label target `Risk`. Tahap kerja difokuskan pada pemahaman data, pembersihan data, dan eksplorasi data (EDA) menggunakan Python dan pustaka analisis data. Audit kualitas data menunjukkan tidak ada baris duplikat, namun terdapat nilai hilang pada `Saving accounts` (183 baris) dan `Checking account` (394 baris) serta kolom indeks redundan `Unnamed: 0`. Setelah penghapusan baris bernilai kosong (`dropna`) dan penghapusan kolom `Unnamed: 0`, tersisa 522 observasi bersih dengan distribusi target `good` sebanyak 291 (55,75%) dan `bad` sebanyak 231 (44,25%). Hasil eksplorasi menunjukkan distribusi variabel numerik miring ke kanan, sedangkan observasi berdurasi pinjaman panjang (`Duration >= 60` bulan, sebanyak 7 baris) seluruhnya berada pada kategori risiko `bad`. Temuan ini menjadi dasar awal untuk tahap lanjutan feature engineering, pemodelan, dan perancangan aplikasi pendukung keputusan kredit.

Kata kunci (3–5 kata):
Credit Risk, Exploratory Data Analysis, Data Cleaning, German Credit Data, Machine Learning

# ====================================================================
BAB I. PENDAHULUAN

1.1 Latar Belakang
Lembaga keuangan dan pemberi pinjaman menghadapi risiko kredit ketika peminjam gagal memenuhi kewajiban pembayaran sesuai kesepakatan. Kesalahan dalam menilai kelayakan kredit dapat menimbulkan kerugian finansial bagi pemberi pinjaman maupun kesulitan keuangan bagi peminjam. Pendekatan Data Science relevan diterapkan karena mampu mengolah data historis nasabah secara sistematis untuk mengidentifikasi pola karakteristik peminjam, mendeteksi anomali, serta menyiapkan dasar analisis dan pemodelan risiko kredit yang terukur.

1.2 Identifikasi dan Rumusan Masalah
Masalah utama yang dikaji adalah bagaimana memahami karakteristik, kualitas data, dan pola hubungan atribut peminjam terhadap kategori risiko kredit (`Risk`) pada dataset `german_credit_data`. Rumusan masalah dalam proyek ini adalah:

1. Bagaimana kondisi kualitas data awal (duplikasi, nilai hilang, dan kolom redundan) pada dataset `german_credit_data` serta dampaknya setelah pembersihan data?

2. Bagaimana distribusi dan pencilan (outlier) pada variabel numerik (`Age`, `Credit amount`, `Duration`) dan variabel kategorikal pada dataset bersih?

3. Bagaimana pola perbandingan fitur-fitur peminjam terhadap kelas target `Risk` (`good` vs `bad`) sebagai landasan tahap lanjutan?

1.3 Tujuan Proyek

1. Melakukan audit kualitas data dan pra-pemrosesan dasar pada dataset `german_credit_data` (pengecekan duplikasi, penanganan nilai hilang, dan penghapusan kolom indeks yang tidak relevan).

2. Menganalisis distribusi univariat dan mendeteksi pencilan pada fitur numerik maupun kategorikal.

3. Mengidentifikasi pola perbedaan profil antara peminjam berkategori `good` dan `bad` serta merumuskan rencana tahap lanjutan (feature engineering, pemodelan, evaluasi, dan deployment).

1.4 Manfaat dan Pengguna Hasil
Hasil analisis eksploratif ini dapat dimanfaatkan oleh analis risiko atau pengembang sistem penilaian kredit sebagai pemahaman awal mengenai kualitas data, pengaruh durasi dan besaran pinjaman, serta kondisi saldo rekening terhadap risiko kredit. Bagi mahasiswa/peneliti, laporan ini menjadi dokumentasi alur kerja analisis data dan dasar pengembangan model klasifikasi risiko kredit berikutnya.

1.5 Ruang Lingkup dan Batasan
Ruang lingkup proyek ini terbatas pada dataset publik `german_credit_data` (1.000 baris awal, 522 baris setelah pembersihan nilai kosong) pada tahap awal pemahaman data, pembersihan data, dan eksplorasi data. Batasan pada laporan ini adalah: (1) pelatihan model prediktif, metrik evaluasi model, confusion matrix, serta implementasi deployment/monitoring belum dijalankan dan dicantumkan sebagai keterbatasan; (2) penghapusan baris yang memiliki nilai kosong (`dropna`) mengurangi jumlah sampel dari 1.000 menjadi 522 sehingga informasi pada baris yang terhapus tidak dianalisis lebih lanjut.

# ====================================================================
BAB II. DATA DAN PEMAHAMAN MASALAH

2.1 Deskripsi Kasus dan Target Analisis
Kasus yang dianalisis adalah klasifikasi risiko kredit peminjam berdasarkan atribut demografis, kondisi rekening tabungan dan giro, status hunian, pekerjaan, tujuan pinjaman, jumlah kredit, dan durasi pinjaman. Unit analisis adalah setiap catatan/baris pengajuan kredit peminjam. Target analisis adalah variabel `Risk` yang terbagi menjadi dua kelas, yaitu `good` (risiko kredit baik) dan `bad` (risiko kredit buruk/gagal bayar).

2.2 Sumber dan Pengumpulan Data
| Aspek | Keterangan |
| Nama dataset | german_credit_data |
| Platform dan URL | Kaggle — https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk/data |
| Pemilik/penerbit data | Leonardo Ferreira |
| Lisensi/ketentuan penggunaan | CC0: Public Domain |
| Tanggal akses | 27 November 2026 |
| Periode data | Tidak tercantum secara eksplisit pada metadata dataset |
| Jumlah observasi | 1.000 baris awal (522 baris setelah penghapusan nilai kosong) |
| Format data | CSV (berkas `german_credit_data.csv`) |

2.3 Deskripsi Variabel / Fitur
| No. | Nama variabel/fitur | Tipe data | Deskripsi | Peran (fitur/target) |
| 1 | Unnamed: 0 | int64 | Nomor indeks baris bawaan file CSV (dihapus saat pembersihan) | Tidak digunakan (dihapus) |
| 2 | Age | int64 | Usia pemohon kredit dalam tahun | Fitur numerik |
| 3 | Sex | object/str | Jenis kelamin pemohon (`male`, `female`) | Fitur kategorikal |
| 4 | Job | int64 | Tingkat kualifikasi pekerjaan (`0`, `1`, `2`, `3`) | Fitur kategorikal/ordinal |
| 5 | Housing | object/str | Status kepemilikan tempat tinggal (`own`, `rent`, `free`) | Fitur kategorikal |
| 6 | Saving accounts | object/str | Kategori saldo tabungan (`little`, `moderate`, `quite rich`, `rich`; terdapat nilai hilang) | Fitur kategorikal |
| 7 | Checking account | object/str | Kategori saldo rekening giro (`little`, `moderate`, `rich`; terdapat nilai hilang) | Fitur kategorikal |
| 8 | Credit amount | int64 | Nominal kredit yang diajukan | Fitur numerik |
| 9 | Duration | int64 | Durasi atau tenor pinjaman dalam bulan | Fitur numerik |
| 10 | Purpose | object/str | Tujuan penggunaan kredit (seperti `car`, `radio/TV`, `furniture/equipment`, `business`, dll.) | Fitur kategorikal |
| 11 | Risk | object/str | Kategori risiko kredit (`good` atau `bad`) | Target |

2.4 Eksplorasi Data (EDA)
Pada dataset bersih (`n = 522`), proporsi target `Risk` terdiri atas 291 observasi `good` (55,75%) dan 231 observasi `bad` (44,25%), sehingga komposisinya relatif lebih berimbang dibandingkan data awal (700 `good` dan 300 `bad`). Variabel numerik `Age` (rata-rata 34,89 tahun, median 31,50 tahun, rentang 19–75 tahun), `Credit amount` (rata-rata 3.278,75, median 2.326,50, rentang 276–18.424), dan `Duration` (rata-rata 21,34 bulan, median 18,00 bulan, rentang 6–72 bulan) seluruhnya menunjukkan distribusi miring ke kanan dengan pencilan atas. Pada variabel kategorikal, pemohon didominasi `male`, `Job` tingkat `2`, `Housing` berstatus `own`, `Saving accounts` kategori `little`, `Checking account` kategori `little` dan `moderate`, serta tujuan pinjaman terbanyak pada `car`. Pada observasi dengan `Duration >= 60` bulan (7 baris), seluruhnya berstatus `bad`.

# ====================================================================
BAB III. METODOLOGI DAN PENGEMBANGAN MODEL

3.1 Alur Kerja Proyek
| Tahap | Aktivitas yang dilakukan | Luaran / bukti |
| 1. Problem Definition | Menetapkan tujuan pemahaman risiko kredit berdasarkan dataset `german_credit_data` dan mendefinisikan fitur serta target `Risk`. | Rumusan masalah, tujuan proyek, dan tabel metadata/variabel |
| 2. Data Preparation | Memeriksa duplikasi, mengaudit nilai hilang pada `Saving accounts` dan `Checking account`, menghapus baris kosong (`dropna`), mereset indeks, menghapus `Unnamed: 0`, dan melakukan EDA. | Dataset bersih (522 baris, 10 kolom), statistik deskriptif, dan grafik eksplorasi |
| 3. Model Building | Belum dilakukan pada tahap ini; direncanakan pada langkah lanjutan setelah tahap feature engineering. | Tercatat sebagai batasan proyek saat ini |
| 4. Model Evaluation | Belum dilakukan karena model belum dibangun. | Tercatat sebagai batasan proyek saat ini |
| 5. Deployment | Belum dilakukan; direncanakan sebagai rancangan lanjutan. | Tercatat sebagai batasan proyek saat ini |
| 6. Monitoring & Maintenance | Belum dilakukan; direncanakan sebagai rancangan lanjutan. | Tercatat sebagai batasan proyek saat ini |

3.2 Data Preparation dan Preprocessing
Data dimuat dari berkas `german_credit_data.csv` menggunakan `pandas`. Pengecekan duplikasi (`df.duplicated().sum()`) menunjukkan 0 baris duplikat. Audit nilai hilang (`df.isna().sum()`) menemukan nilai kosong pada `Saving accounts` (183 baris) dan `Checking account` (394 baris). Baris yang mengandung nilai kosong dihapus menggunakan `df.dropna().reset_index(drop=True)` sehingga menyisakan 522 baris, dan kolom indeks `Unnamed: 0` dihapus menggunakan `df.drop(columns='Unnamed: 0')`. Tahapan lanjutan seperti *encoding* kategorikal, penanganan *outlier*/transformasi skala, dan normalisasi belum diterapkan pada tahap eksplorasi awal ini.

3.3 Feature Engineering / Seleksi Fitur
Pada tahap ini, kolom `Unnamed: 0` dihapus karena merupakan indeks bawaan CSV yang tidak memiliki makna prediktif. Pembuatan fitur baru, *encoding* variabel kategorikal, dan seleksi fitur lanjutan belum dilakukan karena fokus masih pada pemahaman struktur dan distribusi data awal.

3.4 Pembagian Data
| Subset | Proporsi / jumlah | Tujuan |
| Training | Belum dilakukan (rencana pada tahap pemodelan) | Melatih model |
| Validation | Belum dilakukan (rencana pada tahap pemodelan) | Pemilihan model/tuning (jika digunakan) |
| Testing | Belum dilakukan (rencana pada tahap pemodelan) | Evaluasi akhir pada data yang tidak digunakan saat pelatihan |

Pembagian data train/validation/test serta cross-validation belum dilakukan karena eksperimen pemodelan belum dijalankan. Analisis yang dilakukan saat ini bersifat deskriptif dan eksploratif pada keseluruhan dataset bersih (`n = 522`).

3.5 Pemilihan Metode / Algoritma dan Alasan
| Metode / algoritma | Alasan pemilihan | Parameter / konfigurasi |
| Analisis Statistik Deskriptif & EDA | Sesuai untuk memahami distribusi, nilai hilang, pencilan, dan pola awal variabel numerik serta kategorikal sebelum pemodelan. | Menggunakan fungsi ringkasan `pandas` serta visualisasi histogram, *boxplot*, dan *countplot* |
| Algoritma Klasifikasi ML (rencana tahap lanjut) | Belum dipilih/diuji pada laporan ini karena eksperimen model belum dilakukan. | Belum dikonfigurasi |

3.6 Proses Analisis, Pelatihan, dan Tuning
Proses yang telah dijalankan meliputi pemuatan pustaka (`pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`), pembacaan dataset CSV, pemeriksaan struktur (`shape`, `info`, `describe`, `isna`, `duplicated`, `unique`), pembersihan baris kosong dan kolom `Unnamed: 0`, penyaringan kasus `Duration >= 60`, serta pembuatan visualisasi distribusi dan perbandingan terhadap `Risk`. Pelatihan model dan *hyperparameter tuning* tidak dilakukan pada tahap ini.

3.7 Perangkat dan Lingkungan Pengembangan
| Komponen | Perangkat / versi / spesifikasi |
| Bahasa pemrograman | Python 3 |
| Library / framework | `pandas`, `numpy`, `matplotlib`, `seaborn` |
| Lingkungan kerja | Jupyter Notebook |
| Perangkat keras | Tidak dicatat secara spesifik pada notebook |
| Sistem operasi / cloud | Tidak dicatat secara spesifik pada notebook |

# ====================================================================
BAB IV. HASIL DAN EVALUASI

4.1 Hasil Eksplorasi dan Analisis
Setelah pembersihan, jumlah observasi menjadi 522 baris dengan 10 kolom dan tanpa nilai kosong. Pada variabel numerik, nilai tengah (`median`) lebih kecil dari rata-rata (`mean`) untuk `Age` (31,50 vs 34,89), `Credit amount` (2.326,50 vs 3.278,75), dan `Duration` (18,00 vs 21,34), yang menegaskan pola kemiringan ke kanan. Pada variabel kategorikal, mayoritas observasi berada pada `Saving accounts` kategori `little` (412 dari 522) dan `Housing` kategori `own` (349 dari 522). Pada kasus `Duration >= 60` bulan, seluruh 7 observasi tercatat memiliki label `Risk = bad`.

4.2 Hasil Model / Eksperimen (jika menggunakan model)
Eksperimen pelatihan model klasifikasi belum dilakukan pada proyek ini, sehingga belum terdapat hasil prediksi atau perbandingan performa antar-algoritma model.

4.3 Metrik Evaluasi
| Metrik | Nilai | Interpretasi |
| Accuracy (jika relevan) | Belum ada | Belum dihitung karena model belum dilatih |
| Precision | Belum ada | Belum dihitung karena model belum dilatih |
| Recall | Belum ada | Belum dihitung karena model belum dilatih |
| F1-Score | Belum ada | Belum dihitung karena model belum dilatih |
| ROC-AUC / PR-AUC (jika relevan) | Belum ada | Belum dihitung karena model belum dilatih |
| MAE / MSE / RMSE / MAPE (regresi) | Tidak relevan | Kasus merupakan klasifikasi biner risiko kredit (`good`/`bad`), bukan regresi |
| Metrik lain | Belum ada | Belum diterapkan |

4.4 Confusion Matrix / Analisis Error (jika relevan)
Confusion matrix dan analisis kesalahan prediksi model belum tersedia karena tahap pemodelan dan evaluasi belum dilaksanakan. Dari sisi eksplorasi data, seluruh observasi dengan durasi pinjaman `>= 60` bulan teramati berada pada kelas `bad`, yang menunjukkan perlunya perhatian khusus pada pinjaman berdurasi panjang saat pemodelan dilakukan.

4.5 Validasi dan Analisis Kinerja
Validasi silang (*cross-validation*) serta perbandingan kinerja *training* dan *testing* belum dilakukan karena model belum dibangun. Oleh karena itu, indikasi *overfitting* atau *underfitting* pada model belum dapat dievaluasi.

4.6 Pembahasan dan Insight
Hasil eksplorasi menunjukkan bahwa pembersihan nilai kosong pada `Saving accounts` dan `Checking account` menghasilkan data yang lebih lengkap namun mengurangi ukuran sampel menjadi 522 baris dan mengubah proporsi kelas `good` menjadi 55,75% dan `bad` menjadi 44,25%. Pola distribusi yang miring ke kanan serta temuan bahwa seluruh peminjam dengan durasi pinjaman minimal 60 bulan pada data bersih berstatus `bad` memberikan petunjuk awal bahwa tenor pinjaman dan kondisi saldo rekening layak dikaji lebih lanjut. Keterbatasan utama adalah belum adanya model prediktif yang teruji serta potensi bias seleksi akibat penghapusan baris yang memiliki nilai kosong.

# ====================================================================
BAB V. IMPLEMENTASI, DEPLOYMENT, DAN PEMELIHARAAN

5.1 Rancangan Penggunaan Hasil
Hasil analisis eksploratif dapat digunakan sebagai acuan awal bagi analis kredit atau tim pengembang model untuk memahami struktur fitur, kondisi kelengkapan data rekening, serta kecenderungan risiko pada pinjaman berdurasi panjang sebelum menyusun aturan atau model penilaian kredit.

5.2 Deployment (jika dilakukan atau direncanakan)
| Aspek | Penjelasan |
| Bentuk implementasi | Belum dideploy; masih berupa analisis notebook (direncanakan sebagai aplikasi web/dashboard pada tahap lanjutan) |
| Teknologi | Belum diterapkan pada tahap ini |
| Alur input dan output | Belum diimplementasikan |
| Tautan demo / repositori | Belum dicantumkan |

5.3 Monitoring dan Maintenance
Rencana pemantauan performa model, kualitas data, *data drift*, maupun *retraining* belum diimplementasikan karena model dan sistem *deployment* belum dibangun. Pada tahap pengembangan selanjutnya, pemantauan kelengkapan data input dan perubahan distribusi fitur seperti `Credit amount` dan `Duration` perlu dirancang.

5.4 Etika, Privasi, dan Risiko
Dataset berasal dari sumber publik berlisensi CC0 dan tidak menampilkan identitas personal langsung, namun tetap perlu digunakan secara bertanggung jawab. Terdapat risiko bias data apabila model dilatih tanpa mempertimbangkan ketimpangan komposisi kategori (seperti proporsi jenis kelamin, pekerjaan, atau penghapusan baris dengan nilai hilang), serta risiko kesalahan keputusan kredit apabila hasil analisis digunakan tanpa verifikasi lanjutan.

# ====================================================================
BAB VI. KESIMPULAN DAN SARAN

6.1 Kesimpulan
Dataset `german_credit_data` awal memiliki 1.000 baris dan 11 kolom tanpa baris duplikat, namun mengandung nilai hilang pada `Saving accounts` (183 baris) dan `Checking account` (394 baris) serta kolom indeks `Unnamed: 0`. Setelah pembersihan, diperoleh 522 baris bersih dengan 291 `good` (55,75%) dan 231 `bad` (44,25%). Variabel numerik (`Age`, `Credit amount`, `Duration`) berdistribusi miring ke kanan, dan seluruh 7 observasi dengan durasi pinjaman `>= 60` bulan berada pada kategori `bad`. Pemodelan dan evaluasi belum dilakukan pada tahap ini.

6.2 Keterbatasan
Keterbatasan proyek ini meliputi: (1) pemodelan machine learning, evaluasi metrik, *confusion matrix*, dan *deployment* belum dilakukan; (2) penggunaan `dropna()` menghapus 478 baris sehingga mengurangi jumlah data dan berpotensi memengaruhi keterwakilan populasi; (3) spesifikasi perangkat keras dan sistem operasi tidak terdokumentasi di notebook.

6.3 Saran Pengembangan
Pengembangan selanjutnya disarankan untuk: (1) membandingkan penghapusan nilai kosong dengan metode imputasi yang sesuai pada `Saving accounts` dan `Checking account`; (2) melakukan *feature engineering*, *encoding* kategorikal, dan pembagian data train/test secara tepat; (3) melatih dan mengevaluasi model klasifikasi menggunakan metrik yang relevan dengan risiko kredit.

# ====================================================================
DAFTAR PUSTAKA

1. Ferreira, L. (n.d.). German Credit Data with Risk \[Dataset\]. Kaggle. https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk/data

2. McKinney, W. (2010). Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference, 56–61.

3. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering, 9(3), 90–95.

4. Waskom, M. L. (2021). seaborn: statistical data visualization. Journal of Open Source Software, 6(60), 3021.

5. ........................................................................................................................

# ====================================================================
LAMPIRAN

Lampiran A. URL dataset, dokumentasi sumber, dan informasi lisensi.

* URL: https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk/data

* Pemilik/penerbit: Leonardo Ferreira

* Lisensi: CC0: Public Domain

* Tanggal akses: 27 November 2026

Lampiran B. Kode program / tautan repositori.

* Analisis dilakukan menggunakan Python (`pandas`, `numpy`, `matplotlib`, `seaborn`) melalui tahapan pemuatan data, pengecekan `shape`, `info`, `describe`, `isna`, `duplicated`, penghapusan nilai kosong & kolom `Unnamed: 0`, penyaringan `Duration >= 60`, serta visualisasi distribusi dan `Risk`.

Lampiran C. Hasil tambahan: grafik, tabel, confusion matrix, dan eksperimen.

* Ringkasan statistik deskriptif sebelum dan sesudah pembersihan, daftar 7 baris dengan `Duration >= 60`, serta grafik distribusi variabel numerik, kategorikal, dan `Risk`. (Confusion matrix dan hasil eksperimen model belum tersedia karena belum dilakukan).

Lampiran D. Tangkapan layar aplikasi atau demonstrasi deployment (jika ada).

* Tidak ada (tahap deployment belum dilakukan).

Lampiran E. Pernyataan kontribusi dan orisinalitas pekerjaan individu.

* Saya menyatakan bahwa penyusunan laporan proyek akhir ini dikerjakan secara mandiri oleh Thaariq Salam (NIM: 2511532022) sesuai ketentuan tugas individu mata kuliah Pengantar Data Science (DIF61125).

# ====================================================================
LEMBAR UMPAN BALIK / PENILAIAN (Diisi oleh dosen/penilai)

| Kriteria RPS | Skor (1–4) | Catatan / umpan balik |
| Identifikasi masalah | ........ | ........................................ |
| Penerapan prinsip keteknikan | ........ | ........................................ |
| Implementasi prinsip keteknikan | ........ | ........................................ |
| Pengembangan solusi sesuai batasan | ........ | ........................................ |
| Pemaparan hasil dan pembahasan | ........ | ........................................ |
| Analisis kebutuhan | ........ | ........................................ |
| Pengaturan dan manajemen pengerjaan | ........ | ........................................ |
| Analisis dan laporan | ........ | ........................................ |

Nama mahasiswa: Thaariq Salam | NIM: 2511532022 | Tanggal penilaian: ........................