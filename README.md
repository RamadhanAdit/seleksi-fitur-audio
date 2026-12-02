# Proyek 26.20 – Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded

Dashboard Streamlit: MFCC + korelasi/importance (F-score) + SVM.

## 1. Instalasi (sekali saja)
```bash
# disarankan Python 3.10 – 3.13
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## 2. Dataset
Folder `data/` sudah berisi subset Speech Commands v0.02: kelas **on, off, up, down, stop, go**.
Ingin data lebih banyak / kelas lain? (butuh internet, file sumber ±2,3 GB di-stream):
```bash
python ambil_dataset.py --per-kelas 600
python ambil_dataset.py --kelas yes no left right --per-kelas 300
```
Rekaman suara sendiri ditambahkan lewat menu **📂 Dataset** di aplikasi
(disimpan otomatis ke `data/<kelas>/sendiri_*.wav`, 16 kHz, mono, 1 detik).

## 3. Menjalankan
```bash
streamlit run app.py
```
Browser terbuka di http://localhost:8501. Urutan pemakaian:
1. **🤖 Latih & Seleksi Fitur** → klik tombol latih (±30–60 detik).
2. **🎯 Prediksi** → rekam/unggah suara, lihat hasil, simpan ke histori.
3. **🧮 Perhitungan Manual** → bukti perhitungan rumus dengan angka.
4. **📄 Laporan** → unduh laporan .md dan tabel perbandingan .csv.

Rekam lewat mikrofon butuh izin mikrofon di browser (localhost diizinkan).

## Isi folder
| File               | Fungsi                                                          |
|--------------------|-----------------------------------------------------------------|
| `app.py`           | tampilan dashboard (7 menu)                                     |
| `fitur.py`         | semua matematika: preprocessing, MFCC manual, korelasi, F-score |
| `ambil_dataset.py` | unduh subset Speech Commands                                    |
| `data/`            | dataset WAV per kelas                                           |
| `model/`           | model tersimpan + histori pengujian (dibuat otomatis)           |

Catatan: prototipe indikatif untuk pembelajaran, bukan sertifikasi alat.
Dataset Speech Commands © Google, lisensi CC BY 4.0 (Warden, 2018).