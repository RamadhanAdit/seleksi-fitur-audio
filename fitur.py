"""
fitur.py
========
Semua "matematika" proyek ada di file ini, ditulis manual dengan NumPy
(tanpa librosa) supaya setiap langkah MFCC bisa dilihat dan dipahami.

Isi:
1. Baca & validasi WAV
2. Preprocessing (mono, resample 16 kHz, potong/pad 1 detik, normalisasi)
3. MFCC langkah demi langkah
4. Vektor fitur per rekaman (rata-rata MFCC per segmen awal/tengah/akhir + simpangan baku)
5. Seleksi fitur: korelasi Pearson & F-score (importance)
"""
import io
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

# ----------------------------------------------------------------------
# PARAMETER (sama dengan standar pengenalan suara)
# ----------------------------------------------------------------------
SR = 16000          # sampling rate target (Hz) -> sama dengan Speech Commands
DURASI = 1.0        # panjang klip (detik)
PRE_EMPH = 0.97     # koefisien pre-emphasis
FRAME_LEN = 400     # 25 ms x 16000 = 400 sampel per frame
HOP = 160           # 10 ms x 16000 = 160 sampel geser antar frame
N_FFT = 512         # panjang FFT (pangkat 2 terdekat >= 400)
N_MEL = 26          # jumlah filter segitiga Mel
N_MFCC = 13         # jumlah koefisien MFCC yang diambil


# ======================================================================
# 1. BACA & VALIDASI
# ======================================================================
def baca_wav(sumber):
    """Baca WAV dari path / bytes / file upload Streamlit.
    Mengembalikan (sr, sinyal float32 di rentang -1..1, jumlah_kanal)."""
    if hasattr(sumber, "read"):          # file upload / audio_input
        sumber = io.BytesIO(sumber.read())
    elif isinstance(sumber, (bytes, bytearray)):
        sumber = io.BytesIO(sumber)
    sr, x = wavfile.read(sumber)
    kanal = 1 if x.ndim == 1 else x.shape[1]
    # ubah ke float -1..1 sesuai tipe data aslinya (resolusi ADC)
    if x.dtype == np.int16:
        x = x / 32768.0
    elif x.dtype == np.int32:
        x = x / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x - 128) / 128.0
    x = x.astype(np.float32)
    if kanal > 1:                         # stereo -> mono (rata-rata kanal)
        x = x.mean(axis=1)
    return sr, x, kanal


def validasi(sr, x, kanal):
    """Cek format: sampling rate, durasi, kanal, dan apakah sinyal tidak kosong."""
    info = {
        "Sampling rate (Hz)": sr,
        "Jumlah sampel": len(x),
        "Durasi (detik)": round(len(x) / sr, 3),
        "Kanal": "mono" if kanal == 1 else f"{kanal} kanal (diubah ke mono)",
        "Amplitudo puncak": round(float(np.max(np.abs(x))) if len(x) else 0.0, 4),
    }
    peringatan = []
    if sr != SR:
        peringatan.append(f"Sampling rate {sr} Hz akan di-resample ke {SR} Hz.")
    if len(x) / sr > 3:
        peringatan.append("Audio > 3 detik. Hanya bagian bersuara terkuat (1 detik) yang dipakai.")
    if info["Amplitudo puncak"] < 0.01:
        peringatan.append("Sinyal sangat pelan / hampir hening. Hasil bisa tidak akurat.")
    return info, peringatan


# ======================================================================
# 2. PREPROCESSING
# ======================================================================
def preprocessing(x, sr):
    """Resample ke 16 kHz, hilangkan DC, normalisasi, lalu ambil 1 detik
    yang paling 'berenergi' (bagian yang ada suaranya)."""
    if sr != SR:                                   # resample rasional
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g)
    x = x - np.mean(x)                             # buang offset DC
    puncak = np.max(np.abs(x)) + 1e-9
    x = x / puncak * 0.9                           # normalisasi amplitudo
    n = int(SR * DURASI)
    if len(x) < n:                                 # terlalu pendek -> pad nol di kanan & kiri
        kurang = n - len(x)
        x = np.pad(x, (kurang // 2, kurang - kurang // 2))
    elif len(x) > n:                               # terlalu panjang -> cari jendela 1 s berenergi maks
        energi = np.convolve(x ** 2, np.ones(n), mode="valid")
        mulai = int(np.argmax(energi[::160]) * 160)
        x = x[mulai:mulai + n]
    return x.astype(np.float32)


# ======================================================================
# 3. MFCC LANGKAH DEMI LANGKAH
# ======================================================================
def hz_ke_mel(f):
    """Skala Mel meniru telinga manusia: m = 2595 * log10(1 + f/700)."""
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_ke_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def filterbank_mel(n_mel=N_MEL, n_fft=N_FFT, sr=SR):
    """Membuat n_mel filter segitiga yang jaraknya sama di skala Mel."""
    mel_titik = np.linspace(hz_ke_mel(0), hz_ke_mel(sr / 2), n_mel + 2)
    hz_titik = mel_ke_hz(mel_titik)
    bin_titik = np.floor((n_fft + 1) * hz_titik / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1))
    for m in range(1, n_mel + 1):
        kiri, tengah, kanan = bin_titik[m - 1], bin_titik[m], bin_titik[m + 1]
        for k in range(kiri, tengah):                       # sisi naik
            fb[m - 1, k] = (k - kiri) / max(tengah - kiri, 1)
        for k in range(tengah, kanan):                      # sisi turun
            fb[m - 1, k] = (kanan - k) / max(kanan - tengah, 1)
    return fb, hz_titik


def matriks_dct(n_mfcc=N_MFCC, n_mel=N_MEL):
    """DCT-II (ortonormal): c_n = a_n * sum_m S_m * cos(pi*n*(m+0.5)/M)."""
    n = np.arange(n_mfcc)[:, None]
    m = np.arange(n_mel)[None, :]
    D = np.cos(np.pi * n * (m + 0.5) / n_mel)
    D[0] *= np.sqrt(1.0 / n_mel)
    D[1:] *= np.sqrt(2.0 / n_mel)
    return D


def mfcc_langkah(x):
    """Hitung MFCC dan KEMBALIKAN SEMUA HASIL ANTARA (untuk menu perhitungan manual).
    x: sinyal 16 kHz hasil preprocessing."""
    # (1) Pre-emphasis: y[n] = x[n] - 0.97 x[n-1]  -> menguatkan frekuensi tinggi
    y = np.append(x[0], x[1:] - PRE_EMPH * x[:-1])

    # (2) Framing: potong jadi frame 25 ms yang saling tumpang tindih (geser 10 ms)
    n_frame = 1 + (len(y) - FRAME_LEN) // HOP
    idx = np.arange(FRAME_LEN)[None, :] + HOP * np.arange(n_frame)[:, None]
    frames = y[idx]

    # (3) Windowing Hamming: w[n] = 0.54 - 0.46 cos(2*pi*n/(N-1))
    w = np.hamming(FRAME_LEN)
    frames_w = frames * w

    # (4) FFT -> spektrum magnitudo |X[k]| dan power P[k] = |X[k]|^2 / N_FFT
    spek = np.abs(np.fft.rfft(frames_w, n=N_FFT))
    power = (spek ** 2) / N_FFT

    # (5) Filterbank Mel: S_m = sum_k P[k] * H_m[k]
    fb, hz_titik = filterbank_mel()
    mel_energi = power @ fb.T
    mel_energi = np.maximum(mel_energi, 1e-10)

    # (6) Logaritma: telinga mendengar keras-pelan secara logaritmik
    log_mel = np.log(mel_energi)

    # (7) DCT -> koefisien MFCC (ambil 13 pertama)
    D = matriks_dct()
    mfcc = log_mel @ D.T

    return {
        "pre_emphasis": y, "frames": frames, "window": w, "frames_w": frames_w,
        "spektrum": spek, "power": power, "filterbank": fb, "hz_titik": hz_titik,
        "mel_energi": mel_energi, "log_mel": log_mel, "dct": D, "mfcc": mfcc,
    }


def mfcc(x):
    return mfcc_langkah(x)["mfcc"]


# ======================================================================
# 4. VEKTOR FITUR PER REKAMAN
# ======================================================================
# Satu rekaman 1 detik -> 98 frame x 13 MFCC. SVM butuh SATU vektor per rekaman.
# Caranya:
#   (a) buang frame hening: ambil rentang frame yang energinya > (maks - 30 dB)
#   (b) bagi bagian bersuara menjadi 3 segmen waktu: AWAL, TENGAH, AKHIR
#       lalu hitung rata-rata 13 MFCC di tiap segmen (3 x 13 = 39 fitur)
#       -> urutan bunyi ikut tercatat, misal "on" = o..n, "go" = g..o
#   (c) tambah simpangan baku (std) tiap koefisien di seluruh bagian bersuara (13 fitur)
# Total 52 fitur. Seleksi fitur nanti mencari berapa yang benar-benar perlu.
SEGMEN = ["awal", "tengah", "akhir"]
NAMA_FITUR = [f"mfcc{i}_{s}" for s in SEGMEN for i in range(N_MFCC)] + \
             [f"mfcc{i}_std" for i in range(N_MFCC)]
BATAS_HENING_DB = 30


def frame_bersuara(log_mel):
    """Indeks frame awal & akhir bagian bersuara. Energi frame = rata-rata log-Mel.
    30 dB dalam log natural daya = ln(10^3) = 6,91."""
    e = log_mel.mean(axis=1)
    idx = np.where(e > e.max() - np.log(10 ** (BATAS_HENING_DB / 10)))[0]
    return int(idx.min()), int(idx.max()) + 1


def vektor_fitur(m, log_mel):
    """m: matriks MFCC (frame x 13), log_mel: (frame x 26). Hasil: vektor 52 fitur."""
    a, b = frame_bersuara(log_mel)
    v = m[a:b]
    bagian = np.array_split(v, 3)                    # awal, tengah, akhir
    return np.concatenate([p.mean(axis=0) for p in bagian] + [v.std(axis=0)])


def fitur_dari_file(sumber):
    """Pipeline lengkap: baca -> preprocessing -> MFCC -> vektor 26 fitur."""
    sr, x, _ = baca_wav(sumber)
    L = mfcc_langkah(preprocessing(x, sr))
    return vektor_fitur(L["mfcc"], L["log_mel"])


# ======================================================================
# 5. SELEKSI FITUR
# ======================================================================
def korelasi_pearson(a, b):
    """r = sum((a-a_bar)(b-b_bar)) / sqrt(sum(a-a_bar)^2 * sum(b-b_bar)^2)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / np.sqrt((da ** 2).sum() * (db ** 2).sum() + 1e-12))


def f_score(X, y):
    """F-score ANOVA tiap fitur = variansi ANTAR kelas / variansi DALAM kelas.
    Semakin besar F, semakin fitur itu membedakan kelas (importance tinggi)."""
    X, y = np.asarray(X, float), np.asarray(y)
    kelas = np.unique(y)
    N, K = len(y), len(kelas)
    rata_total = X.mean(axis=0)
    ssb = np.zeros(X.shape[1])     # sum of squares between
    ssw = np.zeros(X.shape[1])     # sum of squares within
    for k in kelas:
        Xk = X[y == k]
        ssb += len(Xk) * (Xk.mean(axis=0) - rata_total) ** 2
        ssw += ((Xk - Xk.mean(axis=0)) ** 2).sum(axis=0)
    return (ssb / (K - 1)) / (ssw / (N - K) + 1e-12)


def urutkan_fitur(X, y, batas_korelasi=0.9):
    """Urutkan fitur dari F-score terbesar, tetapi LEWATI fitur yang korelasinya
    |r| > batas dengan fitur yang sudah terpilih (karena isinya mirip/redundan).
    Mengembalikan (urutan_indeks_terpilih, indeks_dibuang, skor_F)."""
    F = f_score(X, y)
    R = np.corrcoef(np.asarray(X, float), rowvar=False)
    terpilih, dibuang = [], []
    for j in np.argsort(-F):
        if any(abs(R[j, i]) > batas_korelasi for i in terpilih):
            dibuang.append(int(j))
        else:
            terpilih.append(int(j))
    return terpilih, dibuang, F
