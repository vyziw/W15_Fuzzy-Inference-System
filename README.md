# Intelligent Human Activity Recognition (HAR) — Kelompok A6

**Mata Kuliah:** Kecerdasan Buatan (TE2514031)  
**Institusi:** Institut Teknologi Kalimantan  
**Topik:** Human Activity Recognition from Smartphone Sensors (UCI HAR, ID 240)

## Anggota dan Pembagian Peran

| NIM | Nama | Fokus Peran |
|---|---|---|
| 04231033 | Ferry Kurniawan | Pipeline utama, EDA, preprocessing anti-data leakage, baseline CNN-LSTM, dan GitHub |
| 04231082 | Stepanus Pabarrung | Genetic Algorithm (GA) untuk seleksi fitur sensor |
| 04231052 | Muhammad Fadhilah Rahman | Particle Swarm Optimization (PSO), hyperparameter tuning, dan evaluasi model |
| 04231015 | Balin Priya Suhada | Fuzzy Inference System (FIS) dan antarmuka Streamlit |

## Ringkasan Proyek

Proyek ini mengembangkan sistem *Human Activity Recognition* menggunakan data sensor smartphone (accelerometer dan gyroscope) dari UCI HAR. Dataset berisi 10.299 sampel, 561 fitur, dan enam kelas aktivitas: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, dan LAYING.

Pipeline sistem yang direncanakan mencakup preprocessing, seleksi fitur menggunakan GA, optimasi hyperparameter menggunakan PSO, klasifikasi menggunakan CNN-LSTM, dan penilaian tingkat keyakinan keluaran menggunakan Fuzzy Inference System.

## Baseline CNN-LSTM — Minggu 12

Notebook baseline proyek menggunakan seluruh 561 fitur dengan arsitektur:

- Input `(561, 1)`
- Conv1D: 32 filter, kernel size 3, aktivasi ReLU
- MaxPooling1D: pool size 2
- LSTM: 64 unit
- Dropout: 0,3
- Dense: 6 kelas, aktivasi softmax

Hasil yang tercatat pada eksekusi baseline W12:

- Test Accuracy: **81,51%**
- Macro F1-Score: **0,81**
- Jumlah sampel test: **2.947**

Angka baseline 81,51% tersebut merupakan hasil yang tercatat pada eksekusi notebook W12.

## Kontribusi Fuzzy Inference System — Minggu 15

FIS menggunakan metode **Mamdani** untuk menghasilkan skor *Activity Confidence* berdasarkan dua masukan dari probabilitas softmax CNN-LSTM:

1. **Maximum Probability** — nilai probabilitas tertinggi dari enam kelas.
2. **Probability Margin** — selisih antara probabilitas tertinggi dan probabilitas tertinggi kedua.

Keluaran FIS dibagi menjadi tiga kategori:

- Low Confidence
- Moderate Confidence
- High Confidence

Sistem menggunakan delapan fuzzy rules. Rincian parameter membership function, aturan, simulasi, dan validasi tersedia pada notebook `W15_FuzzyInferenceSystem_KelompokA6.ipynb`.

### Hasil evaluasi FIS

Berdasarkan CSV probabilitas CNN-LSTM yang dievaluasi di W15:

| Metrik | Hasil |
|---|---:|
| Jumlah sampel test | 2.947 |
| Prediksi benar | 2.370 |
| Prediksi salah | 577 |
| Akurasi CNN-LSTM dari CSV W15 | **80,42%** |
| Rata-rata Activity Confidence (prediksi benar) | **0,7093** |
| Rata-rata Activity Confidence (prediksi salah) | **0,5029** |
| ROC-AUC FIS | **0,7524** |

Akurasi 80,42% dihitung dari CSV yang digunakan untuk validasi FIS W15. Angka tersebut tidak menggantikan catatan akurasi baseline 81,51% dari eksekusi W12; keduanya berasal dari hasil eksekusi yang berbeda dan perlu dibedakan saat membandingkan model.

**Interpretasi penting:** Activity Confidence adalah skor hasil inferensi fuzzy, bukan probabilitas bahwa prediksi pasti benar dan bukan akurasi klasifikasi. Sebagian prediksi yang salah masih dapat memperoleh kategori High.

## Isi Folder

| File | Deskripsi |
|---|---|
| `README.md` | Ringkasan proyek kelompok dan kontribusi FIS |
| `W15_FuzzyInferenceSystem_KelompokA6.ipynb` | Notebook mandiri perancangan dan evaluasi FIS |
| `app.py` | Dashboard Streamlit Kelompok A6 dengan halaman FIS W15 terintegrasi |
| `requirements.txt` | Dependensi dashboard dan FIS |

## Menjalankan Dashboard dari Folder Ini

Instal dependensi:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

Folder ini memuat salinan dashboard kelompok sebagai dasar penggabungan bagian FIS. Saat dipindahkan ke repository kelompok, file root yang sudah ada tidak perlu dihapus atau diganti sampai tim menyepakati integrasi final.
