# Fuzzy Inference System — Kelompok A6

**Kontributor:** Balin Priya Suhada  
**Topik:** Human Activity Recognition (UCI HAR)

Folder ini berisi empat file untuk mendokumentasikan kontribusi Fuzzy Inference System (FIS) secara terpisah dari pekerjaan anggota tim lainnya.

## Isi folder

1. `README.md` — dokumentasi singkat FIS.
2. `W15_FuzzyInferenceSystem_KelompokA6.ipynb` — notebook Google Colab untuk perancangan, simulasi, dan evaluasi FIS.
3. `app.py` — kode Streamlit khusus halaman FIS. File ini berdiri sendiri dan bukan pengganti `app.py` utama kelompok.
4. `requirements.txt` — dependensi yang diperlukan untuk menjalankan notebook/aplikasi FIS.

## Rancangan FIS

Metode inferensi: Mamdani.

Input:
- Maximum Probability: probabilitas tertinggi dari enam kelas CNN-LSTM.
- Probability Margin: selisih probabilitas tertinggi dan tertinggi kedua.

Output:
- Low Confidence
- Moderate Confidence
- High Confidence

Jumlah fuzzy rules: 8.

## Hasil evaluasi W15

Berdasarkan file probabilitas CNN-LSTM yang diuji pada 2.947 data test:

| Metrik | Hasil |
|---|---:|
| Sampel test | 2.947 |
| Prediksi benar | 2.370 |
| Prediksi salah | 577 |
| Akurasi CNN-LSTM dari CSV | 80,42% |
| Mean Activity Confidence (prediksi benar) | 0,7093 |
| Mean Activity Confidence (prediksi salah) | 0,5029 |
| ROC-AUC FIS | 0,7524 |

## Cara membaca hasil

Activity Confidence adalah skor keluaran fuzzy, bukan probabilitas bahwa prediksi pasti benar dan bukan akurasi klasifikasi. Pada pengujian, sebagian prediksi salah masih dapat memperoleh kategori High.

Akurasi 80,42% mengacu pada CSV yang digunakan pada eksekusi W15. Nilai tersebut berbeda dari catatan training baseline pada eksekusi lain (81,51%).

## Catatan integrasi

Folder ini ditambahkan sebagai kontribusi mandiri. Jangan menimpa `app.py` atau `requirements.txt` di root repository kelompok. Integrasi ke dashboard utama dilakukan kemudian setelah koordinasi dengan anggota yang mengelola dashboard.
