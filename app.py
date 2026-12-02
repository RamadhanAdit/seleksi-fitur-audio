"""
app.py  -  Dashboard Streamlit
Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Metode: MFCC + korelasi/importance (F-score) + SVM

Jalankan:   streamlit run app.py
Struktur folder:
    app.py          <- tampilan (file ini)
    fitur.py        <- semua perhitungan matematika (MFCC, korelasi, F-score)
    data/<kelas>/   <- dataset WAV (Speech Commands + rekaman sendiri)
    model/          <- model tersimpan + riwayat pengujian
"""
import os, glob, io, time, datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib
from scipy.io import wavfile
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import fitur as F

# ----------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(FOLDER, "data")
MODEL_DIR = os.path.join(FOLDER, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model_svm.joblib")
RIWAYAT_PATH = os.path.join(MODEL_DIR, "riwayat_pengujian.csv")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Arti tiap label untuk skenario smart home (Speech Commands berbahasa Inggris)
AKSI = {
    "on": "💡 Nyalakan lampu", "off": "🌑 Matikan lampu",
    "up": "🔼 Naikkan kecepatan kipas", "down": "🔽 Turunkan kecepatan kipas",
    "stop": "⏹️ Hentikan perangkat", "go": "▶️ Jalankan perangkat",
    "nyalakan": "💡 Nyalakan lampu", "matikan": "🌑 Matikan lampu",
}

st.set_page_config(page_title="Klasifikasi Perintah Suara", page_icon="🎙️", layout="wide")
# ----------------------------------------------------------------------
# TAMPILAN (gaya "Kartu lembut" - tema gelap) - hanya mengatur warna & bentuk, tidak
# mengubah perhitungan apa pun. Warna dasar diatur di .streamlit/config.toml
# ----------------------------------------------------------------------
WARNA_GRAFIK = ["#4c8dff", "#2dd4bf", "#fbbf24", "#f472b6", "#a78bfa", "#34d399", "#94a3b8"]
import plotly.io as pio
_tema = go.layout.Template(pio.templates["plotly_dark"])
_tema.layout.paper_bgcolor = "rgba(0,0,0,0)"      # grafik menyatu dengan latar kartu gelap
_tema.layout.plot_bgcolor = "rgba(0,0,0,0)"
_tema.layout.colorway = WARNA_GRAFIK
pio.templates["gelap"] = _tema
pio.templates.default = "gelap"
px.defaults.template = "gelap"
px.defaults.color_discrete_sequence = WARNA_GRAFIK

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}

/* kartu angka (st.metric): bayangan halus, warna pastel bergantian */
div[data-testid="stMetric"] {background: #182033; border: 1px solid #26304a; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 2px 10px rgba(0,0,0,0.25);}
div[data-testid="stColumn"]:nth-child(4n+1) div[data-testid="stMetric"] {background: rgba(76,141,255,0.14); border-color: rgba(76,141,255,0.35);}
div[data-testid="stColumn"]:nth-child(4n+2) div[data-testid="stMetric"] {background: rgba(45,212,191,0.12); border-color: rgba(45,212,191,0.35);}
div[data-testid="stColumn"]:nth-child(4n+3) div[data-testid="stMetric"] {background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.35);}
div[data-testid="stColumn"]:nth-child(4n+4) div[data-testid="stMetric"] {background: rgba(244,114,182,0.12); border-color: rgba(244,114,182,0.35);}
div[data-testid="stMetricValue"] {font-weight: 600;}

/* sidebar: menu seperti tombol navigasi */
section[data-testid="stSidebar"] {background: #151b2a; border-right: 1px solid #232b3d;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {padding: 8px 12px; border-radius: 10px;
    margin-bottom: 2px; width: 100%; transition: background .15s;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: #1e2840;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {background: #2563eb;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {color: #fff; font-weight: 600;}
section[data-testid="stSidebar"] div[role="radiogroup"] {width: 100%;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {display: none;}

/* banner judul di Beranda */
.hero {background: linear-gradient(120deg, #1d4ed8, #0f766e); color: #fff; border-radius: 16px;
    padding: 24px 28px; margin: 8px 0 20px;}
.hero h1 {color: #fff; font-size: 2rem; line-height: 1.2; margin: 0 0 6px; padding: 0;}
.hero p {margin: 0; opacity: .9;}

/* kartu langkah alur sistem */
.langkah {background: #182033; border: 1px solid #26304a; border-radius: 12px; padding: 12px 14px; margin-bottom: 10px; min-height: 76px;
    display: flex; gap: 10px; align-items: center;}
.langkah b {flex: none; display: inline-grid; place-items: center; width: 26px; height: 26px;
    border-radius: 50%; background: #2dd4bf; color: #0f1420; font-size: 13px;}

/* kotak rumus di Perhitungan Manual */
.rumus {background: rgba(45,212,191,0.10); border-left: 4px solid #2dd4bf; padding: 10px 14px; border-radius: 8px; margin-bottom: 8px;}

/* expander & tab sedikit lebih rapi */
div[data-testid="stExpander"] details {border-radius: 12px; background: #151b2a;}
button[data-baseweb="tab"] p {font-weight: 500;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# FUNGSI BANTU
# ----------------------------------------------------------------------
def daftar_kelas():
    return sorted(d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)))


def daftar_file():
    """List (path, label, waktu_modifikasi) semua WAV di folder data/."""
    hasil = []
    for k in daftar_kelas():
        for p in sorted(glob.glob(os.path.join(DATA_DIR, k, "*.wav"))):
            hasil.append((p, k, os.path.getmtime(p)))
    return hasil


@st.cache_data(show_spinner="Mengekstrak MFCC dari seluruh dataset...")
def ekstrak_dataset(daftar):
    """Ubah setiap WAV menjadi vektor 52 fitur. Di-cache supaya tidak dihitung ulang."""
    X, y, path = [], [], []
    for p, k, _ in daftar:
        try:
            X.append(F.fitur_dari_file(p)); y.append(k); path.append(p)
        except Exception:
            pass  # file rusak dilewati
    return np.array(X), np.array(y), path


def simpan_wav(x, kelas, awalan="sendiri"):
    """Simpan sinyal 16 kHz (hasil preprocessing) sebagai WAV 16-bit ke data/<kelas>/."""
    os.makedirs(os.path.join(DATA_DIR, kelas), exist_ok=True)
    nama = f"{awalan}_{datetime.datetime.now():%Y%m%d_%H%M%S_%f}.wav"
    wavfile.write(os.path.join(DATA_DIR, kelas, nama), F.SR, (x * 32767).astype(np.int16))
    return nama


def wav_bytes(x, sr=F.SR):
    buf = io.BytesIO(); wavfile.write(buf, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def rekam(label, key):
    """Widget rekam mikrofon (st.audio_input), output WAV 16 kHz."""
    try:
        return st.audio_input(label, key=key, sample_rate=16000)
    except TypeError:            # Streamlit versi lama belum punya sample_rate
        return st.audio_input(label, key=key)


def pilih_audio(key):
    """Tiga cara memasukkan audio: unggah WAV, rekam mikrofon, atau ambil dari dataset.
    Mengembalikan (bytes_wav, nama_sumber) atau (None, None)."""
    t1, t2, t3 = st.tabs(["📤 Unggah WAV", "🎙️ Rekam suara", "📂 Dari dataset"])
    with t1:
        up = st.file_uploader("Pilih file .wav", type=["wav"], key=f"up_{key}")
        if up: return up.getvalue(), up.name
    with t2:
        rec = rekam("Klik mikrofon, ucapkan perintah (±1 detik), klik lagi untuk berhenti", f"rec_{key}")
        if rec: return rec.getvalue(), "rekaman mikrofon"
    with t3:
        kelas = daftar_kelas()
        if kelas:
            c1, c2 = st.columns(2)
            k = c1.selectbox("Kelas", kelas, key=f"k_{key}")
            files = sorted(glob.glob(os.path.join(DATA_DIR, k, "*.wav")))
            if files:
                f = c2.selectbox("File", files, format_func=os.path.basename, key=f"f_{key}")
                if st.checkbox("Pakai file ini", key=f"cb_{key}"):
                    return open(f, "rb").read(), os.path.basename(f)
        else:
            st.info("Dataset masih kosong.")
    return None, None


def proses_audio(data):
    """Baca + validasi + preprocessing. Mengembalikan dict berisi semuanya."""
    sr, x_asli, kanal = F.baca_wav(data)
    info, peringatan = F.validasi(sr, x_asli, kanal)
    x = F.preprocessing(x_asli, sr)
    return {"sr": sr, "x_asli": x_asli, "info": info, "peringatan": peringatan, "x": x}


def muat_model():
    """Muat model tersimpan. Jika gagal (misal versi scikit-learn berbeda), latih ulang saja."""
    try:
        return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    except Exception:
        return None


def grafik_waveform(x, sr, judul="Waveform"):
    t = np.arange(len(x)) / sr
    step = max(1, len(x) // 4000)            # kurangi titik agar ringan
    fig = px.line(x=t[::step], y=x[::step], labels={"x": "waktu (s)", "y": "amplitudo"}, title=judul)
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def grafik_heatmap(z, x_label, y_label, judul, x=None, y=None, skala="Viridis"):
    fig = px.imshow(z, x=x, y=y, origin="lower", aspect="auto", color_continuous_scale=skala,
                    labels={"x": x_label, "y": y_label}, title=judul)
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    return fig


# ----------------------------------------------------------------------
# HALAMAN 1: BERANDA
# ----------------------------------------------------------------------
def halaman_beranda():
    st.markdown("""<div class="hero">
<h1>🎙️ Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded</h1>
<p>Proyek Matematika 3 · Adittio Ramadhan (2126640020) · MFCC + Korelasi/Importance + SVM</p>
</div>""", unsafe_allow_html=True)
    files = daftar_file(); model = muat_model()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎵 Kelas perintah", len(daftar_kelas()))
    c2.metric("🗂️ Jumlah rekaman", len(files))
    c3.metric("🧩 Fitur terpilih", f"{len(model['fitur_idx'])} / {len(F.NAMA_FITUR)}" if model else "–")
    c4.metric("✅ Akurasi uji", f"{model['akurasi_uji']*100:.1f}%" if model else "–")

    st.subheader("Alur sistem")
    langkah = ["Pilih / unggah / rekam audio", "Validasi format & sampling", "Preprocessing (16 kHz, 1 s)",
               "Ekstraksi MFCC (52 fitur)", "Seleksi fitur (korelasi + F-score)", "Latih & uji SVM",
               "Prediksi perintah", "Visualisasi & laporan"]
    cols = st.columns(4)
    for i, l in enumerate(langkah):
        cols[i % 4].markdown(f"<div class='langkah'><b>{i+1}</b>{l}</div>", unsafe_allow_html=True)
    st.subheader("Cara pakai singkat")
    st.markdown("""
1. **📂 Dataset**: cek isi dataset, tambahkan rekaman suara Anda sendiri.
2. **🔊 Analisis Audio**: lihat waveform, spektrum, spektrogram, dan MFCC sebuah audio.
3. **🧮 Perhitungan Manual**: lihat angka-angka setiap rumus langkah demi langkah.
4. **🤖 Latih & Seleksi Fitur**: cari jumlah fitur minimum, bandingkan parameter SVM, lihat confusion matrix.
5. **🎯 Prediksi**: uji perintah suara baru, hasil masuk histori pengujian.
6. **📄 Laporan**: unduh ringkasan hasil.
""")


# ----------------------------------------------------------------------
# HALAMAN 2: DATASET
# ----------------------------------------------------------------------
def halaman_dataset():
    st.title("📂 Dataset")
    files = daftar_file()
    if files:
        df = pd.DataFrame(files, columns=["path", "kelas", "mtime"])
        df["sumber"] = np.where(df["path"].str.contains("sendiri_"), "rekaman sendiri", "Speech Commands")
        hit = df.groupby(["kelas", "sumber"]).size().reset_index(name="jumlah")
        fig = px.bar(hit, x="kelas", y="jumlah", color="sumber", title="Jumlah rekaman per kelas")
        fig.update_layout(height=320)
        st.plotly_chart(fig, width="stretch")
    else:
        st.warning("Folder data/ kosong. Jalankan `python ambil_dataset.py` atau tambahkan rekaman sendiri di bawah.")

    st.subheader("➕ Tambah rekaman suara sendiri")
    st.markdown("Pilih kelas yang sudah ada, atau ketik nama kelas baru (misal **nyalakan**, **matikan**). "
                "Rekam minimal **20–30 kali per kelas** dengan variasi jarak & intonasi agar model belajar dengan baik.")
    c1, c2 = st.columns(2)
    kelas_lama = c1.selectbox("Kelas yang sudah ada", ["(kelas baru)"] + daftar_kelas())
    kelas_baru = c2.text_input("Nama kelas baru (huruf kecil, tanpa spasi)")
    kelas = kelas_baru.strip().lower().replace(" ", "_") if kelas_lama == "(kelas baru)" else kelas_lama

    t1, t2 = st.tabs(["🎙️ Rekam", "📤 Unggah banyak WAV"])
    with t1:
        rec = rekam("Rekam satu perintah", "rec_dataset")
        if rec and kelas and st.button("💾 Simpan rekaman ke dataset", type="primary"):
            hasil = proses_audio(rec.getvalue())
            nama = simpan_wav(hasil["x"], kelas)
            st.success(f"Tersimpan: data/{kelas}/{nama}. Klik ikon tong sampah pada perekam untuk rekam lagi.")
    with t2:
        ups = st.file_uploader("Pilih beberapa file .wav", type=["wav"], accept_multiple_files=True)
        if ups and kelas and st.button("💾 Simpan semua file", type="primary"):
            for u in ups:
                simpan_wav(proses_audio(u.getvalue())["x"], kelas)
            st.success(f"{len(ups)} file disimpan ke data/{kelas}/")
    if not kelas:
        st.caption("Isi nama kelas dulu sebelum menyimpan.")


# ----------------------------------------------------------------------
# HALAMAN 3: ANALISIS AUDIO
# ----------------------------------------------------------------------
def halaman_analisis():
    st.title("🔊 Analisis Audio")
    data, nama = pilih_audio("analisis")
    if data is None:
        st.info("Masukkan audio terlebih dahulu."); return
    a = proses_audio(data)
    st.audio(data)

    st.subheader("1. Validasi format")
    st.dataframe(pd.DataFrame(a["info"].items(), columns=["Parameter", "Nilai"]).astype(str), hide_index=True)
    for p in a["peringatan"]:
        st.warning(p)

    st.subheader("2. Waveform (sebelum & sesudah preprocessing)")
    c1, c2 = st.columns(2)
    c1.plotly_chart(grafik_waveform(a["x_asli"], a["sr"], "Asli"), width="stretch")
    c2.plotly_chart(grafik_waveform(a["x"], F.SR, "Sesudah: 16 kHz, 1 detik, ternormalisasi"), width="stretch")

    L = F.mfcc_langkah(a["x"])
    st.subheader("3. Spektrum (FFT seluruh sinyal)")
    X = np.abs(np.fft.rfft(a["x"]))
    frek = np.fft.rfftfreq(len(a["x"]), 1 / F.SR)
    fig = px.line(x=frek[::4], y=20 * np.log10(X[::4] + 1e-9), labels={"x": "frekuensi (Hz)", "y": "magnitudo (dB)"})
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("4. Spektrogram & MFCC")
    n_frame = L["power"].shape[0]
    t_frame = np.arange(n_frame) * F.HOP / F.SR
    frek_bin = np.arange(L["power"].shape[1]) * F.SR / F.N_FFT
    c1, c2 = st.columns(2)
    c1.plotly_chart(grafik_heatmap(10 * np.log10(L["power"].T + 1e-10), "waktu (s)", "frekuensi (Hz)",
                                   "Spektrogram (dB)", x=t_frame, y=frek_bin, skala="Magma"), width="stretch")
    c2.plotly_chart(grafik_heatmap(L["mfcc"].T, "waktu (s)", "koefisien", "MFCC (13 koefisien x frame)",
                                   x=t_frame, y=list(range(1, 14))), width="stretch")

    st.subheader("5. Vektor fitur (52 angka yang masuk ke SVM)")
    a0, b0 = F.frame_bersuara(L["log_mel"])
    st.caption(f"Bagian bersuara: frame {a0} sampai {b0-1} (≈ {a0*10} ms – {b0*10} ms)")
    v = F.vektor_fitur(L["mfcc"], L["log_mel"])
    st.dataframe(pd.DataFrame([v], columns=F.NAMA_FITUR).round(3), hide_index=True)


# ----------------------------------------------------------------------
# HALAMAN 4: PERHITUNGAN MANUAL
# ----------------------------------------------------------------------
def rumus(teks):
    st.markdown(f"<div class='rumus'>{teks}</div>", unsafe_allow_html=True)


def halaman_manual():
    st.title("🧮 Perhitungan Manual")
    st.caption("Setiap rumus ditampilkan dengan angka asli dari audio yang Anda pilih, "
               "lalu dibandingkan dengan hasil komputer agar terbukti sama.")
    data, nama = pilih_audio("manual")
    if data is None:
        st.info("Pilih audio dulu (paling mudah: tab 📂 Dari dataset)."); return
    x = proses_audio(data)["x"]
    L = F.mfcc_langkah(x)
    bagian = st.radio("Bagian", ["A. MFCC", "B. Seleksi fitur (korelasi & F-score)", "C. SVM"], horizontal=True)

    if bagian.startswith("A"):
        manual_mfcc(x, L)
    elif bagian.startswith("B"):
        manual_seleksi()
    else:
        manual_svm(F.vektor_fitur(L["mfcc"], L["log_mel"]))


def manual_mfcc(x, L):
    # pilih frame yang paling berenergi supaya angkanya tidak nol semua
    f = int(np.argmax((L["frames"] ** 2).sum(axis=1)))
    n0 = f * F.HOP
    st.markdown(f"Contoh perhitungan memakai **frame ke-{f}** (frame paling berenergi), mulai sampel ke-{n0}.")

    with st.expander("Langkah 0 · Sampling (ADC)", expanded=True):
        rumus("x[n] = x(n·T<sub>s</sub>),  T<sub>s</sub> = 1/f<sub>s</sub> = 1/16000 = 62,5 µs. "
              "1 detik → 16000 sampel.")
        st.dataframe(pd.DataFrame({"n": np.arange(n0, n0 + 6), "t (ms)": np.arange(n0, n0 + 6) / 16,
                                   "x[n]": x[n0:n0 + 6]}).round(5), hide_index=True)

    with st.expander("Langkah 1 · Pre-emphasis"):
        rumus("y[n] = x[n] − 0,97 · x[n−1]   (menguatkan frekuensi tinggi)")
        rows = []
        for n in range(n0 + 1, n0 + 6):
            rows.append({"n": n, "x[n]": round(x[n], 5), "x[n-1]": round(x[n-1], 5),
                         "substitusi": f"{x[n]:.5f} − 0,97×({x[n-1]:.5f})", "y[n]": round(L['pre_emphasis'][n], 5)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    with st.expander("Langkah 2 · Framing"):
        rumus(f"Panjang frame N = 25 ms × 16000 = {F.FRAME_LEN} sampel, geser (hop) = 10 ms = {F.HOP} sampel.<br>"
              f"Jumlah frame = 1 + ⌊(16000 − 400)/160⌋ = 1 + ⌊97,5⌋ = <b>{L['frames'].shape[0]}</b> frame")

    with st.expander("Langkah 3 · Window Hamming"):
        rumus("w[n] = 0,54 − 0,46·cos(2πn/(N−1)),  N = 400.  Frame dikali window agar ujungnya halus.")
        rows = []
        for n in [0, 1, 100, 199, 399]:
            w = 0.54 - 0.46 * np.cos(2 * np.pi * n / 399)
            rows.append({"n": n, "cos(2πn/399)": round(np.cos(2*np.pi*n/399), 5), "w[n]": round(w, 5),
                         "frame[n]": round(L["frames"][f, n], 5), "frame[n]·w[n]": round(L["frames_w"][f, n], 5)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        fig = px.line(y=L["window"], labels={"index": "n", "y": "w[n]"}); fig.update_layout(height=200)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Langkah 4 · DFT / FFT"):
        rumus("X[k] = Σ<sub>n=0</sub><sup>N−1</sup> x[n]·e<sup>−j2πkn/N</sup> = Σ x[n]cos(2πkn/N) − j Σ x[n]sin(2πkn/N),"
              "  N = 512 (frame 400 sampel + 112 nol).  Frekuensi bin: f<sub>k</sub> = k·f<sub>s</sub>/N = k × 31,25 Hz")
        fw = np.pad(L["frames_w"][f], (0, F.N_FFT - F.FRAME_LEN))
        k = int(np.argmax(L["spektrum"][f]))
        n = np.arange(F.N_FFT)
        re = np.sum(fw * np.cos(2 * np.pi * k * n / F.N_FFT))
        im = -np.sum(fw * np.sin(2 * np.pi * k * n / F.N_FFT))
        st.markdown(f"Contoh bin **k = {k}** (puncak spektrum) → f = {k} × 31,25 = **{k*31.25:.1f} Hz**")
        st.markdown(f"- Bagian real = Σ x[n]cos(…) = **{re:.4f}**  \n- Bagian imajiner = −Σ x[n]sin(…) = **{im:.4f}**  \n"
                    f"- |X[k]| = √(re² + im²) = √({re:.4f}² + {im:.4f}²) = **{np.hypot(re, im):.4f}**  \n"
                    f"- Hasil FFT NumPy: **{L['spektrum'][f, k]:.4f}** ✅  \n"
                    f"- Power P[k] = |X[k]|²/N = {np.hypot(re, im):.4f}²/512 = **{L['power'][f, k]:.4f}**")
        fig = px.line(x=np.arange(257) * 31.25, y=L["power"][f], labels={"x": "frekuensi (Hz)", "y": "P[k]"},
                      title=f"Power spectrum frame {f}"); fig.update_layout(height=250)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Langkah 5 · Filterbank Mel"):
        rumus("mel(f) = 2595·log<sub>10</sub>(1 + f/700).  Contoh: mel(1000) = 2595·log<sub>10</sub>(1+1000/700) "
              f"= <b>{F.hz_ke_mel(1000):.2f}</b> mel.<br>"
              f"Rentang 0–8000 Hz = 0–{F.hz_ke_mel(8000):.1f} mel dibagi rata jadi {F.N_MEL}+2 titik → {F.N_MEL} filter segitiga.<br>"
              "Energi filter ke-m: S<sub>m</sub> = Σ<sub>k</sub> P[k]·H<sub>m</sub>[k]")
        fb = L["filterbank"]
        fig = go.Figure()
        for m in range(F.N_MEL):
            fig.add_trace(go.Scatter(x=np.arange(257) * 31.25, y=fb[m], mode="lines", showlegend=False))
        fig.update_layout(height=230, title="26 filter segitiga Mel", xaxis_title="Hz", margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        m = 4
        nz = np.nonzero(fb[m])[0]
        rows = [{"k": int(k), "f (Hz)": k * 31.25, "P[k]": round(L["power"][f, k], 5), "H_m[k]": round(fb[m, k], 4),
                 "P·H": round(L["power"][f, k] * fb[m, k], 5)} for k in nz]
        st.markdown(f"Contoh filter **m = {m+1}** (bin {nz[0]}–{nz[-1]}):")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown(f"S<sub>{m+1}</sub> = jumlah kolom P·H = **{sum(r['P·H'] for r in rows):.5f}**  "
                    f"(komputer: {L['mel_energi'][f, m]:.5f}) ✅", unsafe_allow_html=True)

    with st.expander("Langkah 6 · Logaritma"):
        rumus("log S<sub>m</sub> = ln(S<sub>m</sub>)   (telinga mendengar keras-pelan secara logaritmik)")
        st.dataframe(pd.DataFrame({"m": np.arange(1, 9), "S_m": L["mel_energi"][f, :8], "ln S_m": L["log_mel"][f, :8]}).round(5),
                     hide_index=True)

    with st.expander("Langkah 7 · DCT → MFCC"):
        rumus("c<sub>n</sub> = a<sub>n</sub> Σ<sub>m=0</sub><sup>M−1</sup> ln S<sub>m</sub> · cos(πn(m+0,5)/M),  M = 26, "
              "a<sub>0</sub> = √(1/M), a<sub>n</sub> = √(2/M)")
        n = 1
        suku = L["log_mel"][f] * np.cos(np.pi * n * (np.arange(26) + 0.5) / 26)
        st.markdown(f"Contoh **c<sub>1</sub>**: √(2/26) × Σ (ln S<sub>m</sub> × cos(π·1·(m+0,5)/26))", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"m": np.arange(26), "ln S_m": L["log_mel"][f],
                                   "cos(π(m+0,5)/26)": np.cos(np.pi * (np.arange(26) + 0.5) / 26),
                                   "hasil kali": suku}).round(4).T, width="stretch")
        st.markdown(f"Σ = {suku.sum():.4f} → c₁ = {np.sqrt(2/26):.4f} × {suku.sum():.4f} = **{np.sqrt(2/26)*suku.sum():.4f}** "
                    f"(komputer: {L['mfcc'][f, 1]:.4f}) ✅")
        st.markdown("13 MFCC frame ini:")
        st.dataframe(pd.DataFrame([L["mfcc"][f]], columns=[f"c{i}" for i in range(13)]).round(3), hide_index=True)

    with st.expander("Langkah 8 · Ringkas jadi 52 fitur"):
        e = L["log_mel"].mean(axis=1)
        a0, b0 = F.frame_bersuara(L["log_mel"])
        rumus("(a) Energi frame E<sub>t</sub> = rata-rata ln S<sub>m</sub>. Frame bersuara jika E<sub>t</sub> > E<sub>maks</sub> − ln(10³) "
              "(= 30 dB di bawah frame terkuat).<br>(b) Bagian bersuara dibagi 3 segmen: awal, tengah, akhir → "
              "mean<sub>i,s</sub> = (1/T<sub>s</sub>) Σ<sub>t∈s</sub> c<sub>i</sub>[t] → 3 × 13 = 39 fitur.<br>"
              "(c) std<sub>i</sub> = √((1/T) Σ (c<sub>i</sub>[t] − c̄<sub>i</sub>)²) → 13 fitur.  Total 52 fitur.")
        st.markdown(f"E<sub>maks</sub> = {e.max():.3f}, ambang = {e.max():.3f} − 6,908 = **{e.max()-6.908:.3f}** → "
                    f"frame bersuara **{a0} … {b0-1}** ({b0-a0} frame)", unsafe_allow_html=True)
        fig = px.line(y=e, labels={"index": "frame", "y": "energi E_t"}); fig.add_hline(y=e.max() - 6.908, line_dash="dash")
        fig.add_vrect(x0=a0, x1=b0 - 1, fillcolor="green", opacity=0.1); fig.update_layout(height=220)
        st.plotly_chart(fig, width="stretch")
        seg = np.array_split(L["mfcc"][a0:b0, 1], 3)
        st.markdown("Contoh koefisien c₁:  " + "  ·  ".join(
            f"{n}: Σ/{len(p)} = {p.sum():.3f}/{len(p)} = **{p.mean():.4f}**" for n, p in zip(F.SEGMEN, seg)))


def manual_seleksi():
    files = daftar_file()
    if len(set(k for _, k, _ in files)) < 2:
        st.warning("Butuh minimal 2 kelas di dataset."); return
    X, y, _ = ekstrak_dataset(tuple(files))
    Fs = F.f_score(X, y)
    j = int(np.argmax(Fs)); j2 = int(np.argsort(-Fs)[1])
    st.subheader("B1. Korelasi Pearson (mencari fitur yang redundan)")
    rumus("r = Σ(a<sub>i</sub>−ā)(b<sub>i</sub>−b̄) / √(Σ(a<sub>i</sub>−ā)² · Σ(b<sub>i</sub>−b̄)²).  "
          "|r| mendekati 1 → dua fitur membawa informasi yang sama → cukup simpan salah satu.")
    a, b = X[:6, j], X[:6, j2]
    da, db = a - a.mean(), b - b.mean()
    st.markdown(f"Contoh dengan **6 rekaman pertama**, a = {F.NAMA_FITUR[j]}, b = {F.NAMA_FITUR[j2]}:")
    st.dataframe(pd.DataFrame({"a": a, "b": b, "a−ā": da, "b−b̄": db, "(a−ā)(b−b̄)": da * db,
                               "(a−ā)²": da ** 2, "(b−b̄)²": db ** 2}).round(4), hide_index=True)
    st.markdown(f"ā = {a.mean():.4f}, b̄ = {b.mean():.4f}  \nr = {(da*db).sum():.4f} / √({(da**2).sum():.4f} × {(db**2).sum():.4f}) "
                f"= **{F.korelasi_pearson(a, b):.4f}**  \nDengan seluruh {len(y)} rekaman: r = **{F.korelasi_pearson(X[:, j], X[:, j2]):.4f}**")

    st.subheader("B2. F-score / importance (seberapa kuat fitur membedakan kelas)")
    rumus("F = [Σ<sub>k</sub> n<sub>k</sub>(x̄<sub>k</sub> − x̄)² / (K−1)] / [Σ<sub>k</sub>Σ<sub>i∈k</sub>(x<sub>i</sub> − x̄<sub>k</sub>)² / (N−K)]"
          "  = variansi antar kelas / variansi dalam kelas")
    xj = X[:, j]; rata = xj.mean(); kelas = np.unique(y)
    rows = []
    for k in kelas:
        xk = xj[y == k]
        rows.append({"kelas": k, "n_k": len(xk), "rata-rata x̄_k": xk.mean(), "n_k(x̄_k−x̄)²": len(xk) * (xk.mean() - rata) ** 2,
                     "Σ(x_i−x̄_k)²": ((xk - xk.mean()) ** 2).sum()})
    df = pd.DataFrame(rows)
    st.markdown(f"Fitur dengan F terbesar: **{F.NAMA_FITUR[j]}**, rata-rata total x̄ = {rata:.4f}")
    st.dataframe(df.round(4), hide_index=True)
    N, K = len(y), len(kelas)
    ssb, ssw = df.iloc[:, 3].sum(), df.iloc[:, 4].sum()
    st.markdown(f"SSB = {ssb:.3f}, SSW = {ssw:.3f}, K = {K}, N = {N}  \n"
                f"F = ({ssb:.3f}/{K-1}) / ({ssw:.3f}/{N-K}) = {ssb/(K-1):.3f} / {ssw/(N-K):.4f} = **{(ssb/(K-1))/(ssw/(N-K)):.2f}**  \n"
                f"(komputer: {Fs[j]:.2f}) ✅")


def manual_svm(v):
    model = muat_model()
    if model is None:
        st.warning("Latih model dulu di menu 🤖 Latih & Seleksi Fitur."); return
    pipe, idx = model["pipeline"], model["fitur_idx"]
    scaler, svm = pipe.named_steps["standardscaler"], pipe.named_steps["svc"]
    nama = [F.NAMA_FITUR[i] for i in idx]

    st.subheader("C1. Ambil fitur terpilih & standardisasi (z-score)")
    rumus("z = (x − μ) / σ,  μ dan σ dihitung dari data latih")
    xs = v[idx]; z = scaler.transform([xs])[0]
    st.dataframe(pd.DataFrame({"fitur": nama, "x": xs, "μ": scaler.mean_, "σ": scaler.scale_, "z": z}).round(4), hide_index=True)

    st.subheader("C2. Fungsi keputusan SVM")
    kelas = svm.classes_
    if svm.kernel == "linear":
        rumus("f(z) = w·z + b = Σ w<sub>i</sub>z<sub>i</sub> + b.  f > 0 → kelas pertama, f < 0 → kelas kedua")
    else:
        rumus("f(z) = Σ<sub>i</sub> α<sub>i</sub>y<sub>i</sub>·K(sv<sub>i</sub>, z) + b,  "
              f"kernel RBF: K(a,z) = exp(−γ‖a − z‖²),  γ = {svm._gamma:.4f}")
    # Hitung keputusan setiap pasangan kelas (one-vs-one) secara manual
    start = np.concatenate([[0], np.cumsum(svm.n_support_)])
    K_all = np.exp(-svm._gamma * ((svm.support_vectors_ - z) ** 2).sum(axis=1)) if svm.kernel == "rbf" \
        else svm.support_vectors_ @ z
    pasangan, p, suara = [], 0, {k: 0 for k in kelas}
    for i in range(len(kelas)):
        for j in range(i + 1, len(kelas)):
            si, sj = slice(start[i], start[i+1]), slice(start[j], start[j+1])
            f = (svm.dual_coef_[j-1, si] * K_all[si]).sum() + (svm.dual_coef_[i, sj] * K_all[sj]).sum() + svm.intercept_[p]
            menang = kelas[i] if f > 0 else kelas[j]
            suara[menang] += 1
            pasangan.append({"pasangan": f"{kelas[i]} vs {kelas[j]}", "f(z)": round(f, 4), "pemenang": menang})
            p += 1
    if svm.kernel == "rbf":
        st.markdown("Contoh menghitung kernel untuk 3 support vector pertama:")
        rows = []
        for s in range(3):
            d2 = ((svm.support_vectors_[s] - z) ** 2).sum()
            rows.append({"SV ke-": s, "‖sv − z‖²": round(d2, 4), "−γ‖sv−z‖²": round(-svm._gamma * d2, 4), "K = exp(...)": round(np.exp(-svm._gamma * d2), 5)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown(f"Model memakai **{len(svm.support_vectors_)} support vector**. Untuk {len(kelas)} kelas ada "
                f"{len(kelas)}·({len(kelas)}−1)/2 = **{len(pasangan)} pengklasifikasi biner (one-vs-one)**:")
    st.dataframe(pd.DataFrame(pasangan), hide_index=True)
    st.subheader("C3. Voting")
    st.dataframe(pd.DataFrame(suara.items(), columns=["kelas", "jumlah suara"]).sort_values("jumlah suara", ascending=False), hide_index=True)
    hasil_manual = max(suara, key=suara.get)
    st.success(f"Hasil manual: **{hasil_manual}**  ·  hasil sklearn: **{pipe.predict([xs])[0]}**")


# ----------------------------------------------------------------------
# HALAMAN 5: LATIH & SELEKSI FITUR
# ----------------------------------------------------------------------
def halaman_latih():
    st.title("🤖 Latih Model & Seleksi Fitur")
    files = daftar_file()
    kelas = sorted(set(k for _, k, _ in files))
    if len(kelas) < 2:
        st.warning("Butuh minimal 2 kelas berisi rekaman."); return

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        pilih = c1.multiselect("Kelas yang dipakai", kelas, default=kelas)
        batas = c2.slider("Batas korelasi (buang fitur jika |r| >)", 0.5, 1.0, 0.9, 0.05)
        toleransi = c3.slider("Toleransi akurasi fitur minimum (%)", 0.5, 5.0, 2.0, 0.5)
        mulai = st.button("🚀 Ekstrak fitur, seleksi, latih & evaluasi", type="primary")
    if not mulai:
        model = muat_model()
        if model: tampilkan_hasil(model)
        return

    X, y, _ = ekstrak_dataset(tuple(files))
    m = np.isin(y, pilih); X, y = X[m], y[m]
    # 80% latih, 20% uji. Seleksi fitur HANYA memakai data latih (agar adil).
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    with st.spinner("Menghitung korelasi & F-score..."):
        urutan, dibuang, Fs = F.urutkan_fitur(Xtr, ytr, batas)

    with st.spinner("Menguji akurasi untuk 1..N fitur (5-fold cross validation)..."):
        kurva = []
        for k in range(1, len(urutan) + 1):
            pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale"))
            cv = cross_val_score(pipe, Xtr[:, urutan[:k]], ytr, cv=5).mean()
            kurva.append({"jumlah fitur": k, "akurasi CV": cv})
        kurva = pd.DataFrame(kurva)
        terbaik = kurva["akurasi CV"].max()
        k_min = int(kurva[kurva["akurasi CV"] >= terbaik - toleransi / 100]["jumlah fitur"].min())
        idx = urutan[:k_min]

    with st.spinner("Membandingkan parameter SVM..."):
        banding = []
        for nama_set, ii in [(f"{k_min} fitur terpilih", idx), (f"{len(F.NAMA_FITUR)} fitur (semua)", list(range(len(F.NAMA_FITUR))))]:
            for ker in ["linear", "rbf"]:
                for C in [0.1, 1, 10]:
                    p = make_pipeline(StandardScaler(), SVC(kernel=ker, C=C, gamma="scale"))
                    cv = cross_val_score(p, Xtr[:, ii], ytr, cv=5).mean()
                    p.fit(Xtr[:, ii], ytr)
                    banding.append({"set fitur": nama_set, "kernel": ker, "C": C, "akurasi CV latih": cv,
                                    "akurasi uji": accuracy_score(yte, p.predict(Xte[:, ii])),
                                    "jumlah SV": int(p[-1].n_support_.sum())})
        banding = pd.DataFrame(banding)
        best = banding[banding["set fitur"].str.contains("terpilih")].sort_values("akurasi CV latih", ascending=False).iloc[0]

    pipe = make_pipeline(StandardScaler(), SVC(kernel=best["kernel"], C=best["C"], gamma="scale", probability=True, random_state=0))
    pipe.fit(Xtr[:, idx], ytr)
    pred = pipe.predict(Xte[:, idx])
    model = {
        "pipeline": pipe, "fitur_idx": idx, "kelas": list(pipe.classes_), "urutan": urutan, "dibuang": dibuang,
        "f_score": Fs, "korelasi": np.corrcoef(Xtr, rowvar=False), "kurva": kurva, "banding": banding,
        "akurasi_uji": accuracy_score(yte, pred), "cm": confusion_matrix(yte, pred, labels=pipe.classes_),
        "laporan": classification_report(yte, pred, output_dict=True, zero_division=0),
        "n_latih": len(ytr), "n_uji": len(yte), "batas": batas, "toleransi": toleransi,
        "kernel": best["kernel"], "C": best["C"], "waktu": f"{datetime.datetime.now():%Y-%m-%d %H:%M}",
    }
    joblib.dump(model, MODEL_PATH)
    st.success("Model dilatih & disimpan ke model/model_svm.joblib")
    tampilkan_hasil(model)


def tampilkan_hasil(m):
    st.subheader("Ringkasan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur minimum", f"{len(m['fitur_idx'])} dari {len(F.NAMA_FITUR)}", f"-{100*(1-len(m['fitur_idx'])/len(F.NAMA_FITUR)):.0f}% data", delta_color="off")
    c2.metric("Akurasi uji", f"{m['akurasi_uji']*100:.1f}%")
    c3.metric("Model SVM", f"{m['kernel'].upper()} · C={m['C']:g}")
    c4.metric("Data latih / uji", f"{m['n_latih']} / {m['n_uji']}")

    t1, t2, t3, t4, t5 = st.tabs(["📊 Importance", "🔗 Korelasi", "📉 Fitur vs akurasi", "⚖️ Perbandingan model", "🧩 Confusion matrix"])
    with t1:
        df = pd.DataFrame({"fitur": F.NAMA_FITUR, "F-score": m["f_score"]})
        df["status"] = "dibuang (redundan)"
        df.loc[df.index.isin(m["urutan"]), "status"] = "kandidat"
        df.loc[df.index.isin(m["fitur_idx"]), "status"] = "TERPILIH"
        df = df.sort_values("F-score", ascending=False)
        fig = px.bar(df, x="fitur", y="F-score", color="status", title="Importance tiap fitur (F-score ANOVA)",
                     color_discrete_map={"TERPILIH": "#4c8dff", "kandidat": "#2dd4bf", "dibuang (redundan)": "#475569"})
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Fitur terpilih:** " + ", ".join(F.NAMA_FITUR[i] for i in m["fitur_idx"]))
    with t2:
        st.plotly_chart(px.imshow(m["korelasi"], x=F.NAMA_FITUR, y=F.NAMA_FITUR, zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r", title="Matriks korelasi Pearson antar fitur"),
                        width="stretch")
        st.caption(f"Fitur yang dibuang karena |r| > {m['batas']} dengan fitur lain yang lebih penting: "
                   + (", ".join(F.NAMA_FITUR[i] for i in m["dibuang"]) or "tidak ada"))
    with t3:
        fig = px.line(m["kurva"], x="jumlah fitur", y="akurasi CV", markers=True, title="Akurasi vs jumlah fitur (SVM RBF C=1, 5-fold CV data latih)")
        fig.add_vline(x=len(m["fitur_idx"]), line_dash="dash", line_color="#fbbf24",
                      annotation_text=f"fitur minimum = {len(m['fitur_idx'])}")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Fitur minimum = jumlah fitur terkecil yang akurasinya ≥ (akurasi terbaik − {m['toleransi']}%).")
    with t4:
        st.dataframe(m["banding"].style.format({"akurasi CV latih": "{:.3f}", "akurasi uji": "{:.3f}"}), hide_index=True,
                     width="stretch")
        st.caption("Model terbaik dipilih dari akurasi CV data latih (bukan data uji) agar penilaian jujur.")
    with t5:
        fig = px.imshow(m["cm"], x=m["kelas"], y=m["kelas"], text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "prediksi", "y": "sebenarnya"}, title="Confusion matrix (data uji)")
        st.plotly_chart(fig, width="stretch")
        lap = pd.DataFrame(m["laporan"]).T.round(3)
        st.dataframe(lap, width="stretch")


# ----------------------------------------------------------------------
# HALAMAN 6: PREDIKSI
# ----------------------------------------------------------------------
def halaman_prediksi():
    st.title("🎯 Prediksi Perintah Suara")
    model = muat_model()
    if model is None:
        st.warning("Belum ada model. Latih dulu di menu 🤖 Latih & Seleksi Fitur."); return
    data, nama = pilih_audio("prediksi")
    if data is not None:
        a = proses_audio(data)
        for p in a["peringatan"]: st.warning(p)
        t0 = time.perf_counter()
        L = F.mfcc_langkah(a["x"])
        v = F.vektor_fitur(L["mfcc"], L["log_mel"])[model["fitur_idx"]]
        prob = model["pipeline"].predict_proba([v])[0]
        hasil = model["pipeline"].predict([v])[0]
        latensi = (time.perf_counter() - t0) * 1000
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.audio(data)
            st.metric("Perintah terdeteksi", hasil.upper())
            st.markdown(f"### {AKSI.get(hasil, '➡️ ' + hasil)}")
            st.caption(f"Keyakinan {prob.max()*100:.1f}% · waktu proses {latensi:.1f} ms · {len(v)} fitur")
            if prob.max() < 0.5:
                st.warning("Keyakinan rendah: perintah mungkin tidak dikenal / terlalu bising.")
        with c2:
            fig = px.bar(x=prob, y=model["pipeline"].classes_, orientation="h", labels={"x": "probabilitas", "y": ""})
            fig.update_layout(height=260, margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        benar = st.selectbox("Label sebenarnya (opsional, untuk histori akurasi)", ["(tidak diisi)"] + model["kelas"])
        if st.button("📝 Simpan ke histori pengujian"):
            baris = pd.DataFrame([{"waktu": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "sumber": nama,
                                   "prediksi": hasil, "keyakinan": round(prob.max(), 3),
                                   "label_sebenarnya": "" if benar.startswith("(") else benar, "latensi_ms": round(latensi, 1)}])
            baris.to_csv(RIWAYAT_PATH, mode="a", header=not os.path.exists(RIWAYAT_PATH), index=False)
            st.success("Tersimpan.")

    st.subheader("🕘 Histori pengujian")
    if os.path.exists(RIWAYAT_PATH):
        h = pd.read_csv(RIWAYAT_PATH).fillna("")
        st.dataframe(h.iloc[::-1], hide_index=True, width="stretch")
        isi = h[h["label_sebenarnya"] != ""]
        if len(isi):
            st.metric("Akurasi histori (yang berlabel)", f"{(isi['prediksi'] == isi['label_sebenarnya']).mean()*100:.1f}%  dari {len(isi)} uji")
        st.download_button("⬇️ Unduh histori (CSV)", h.to_csv(index=False), "riwayat_pengujian.csv")
    else:
        st.caption("Belum ada histori.")


# ----------------------------------------------------------------------
# HALAMAN 7: LAPORAN
# ----------------------------------------------------------------------
def halaman_laporan():
    st.title("📄 Laporan")
    m = muat_model()
    if m is None:
        st.warning("Latih model dulu."); return
    jumlah = pd.Series([k for _, k, _ in daftar_file()]).value_counts().sort_index()
    teks = f"""# Laporan Proyek Matematika 3 – Seleksi Fitur Audio untuk Klasifikasi Perintah Embedded
Waktu pelatihan: {m['waktu']}

## Data
Kelas: {', '.join(m['kelas'])}
Jumlah per kelas: {', '.join(f'{k}={v}' for k, v in jumlah.items())}
Data latih / uji: {m['n_latih']} / {m['n_uji']} (split 80:20, stratified)
Preprocessing: mono, 16 kHz, 1 detik, normalisasi amplitudo

## Ekstraksi fitur
MFCC: frame 25 ms, hop 10 ms, Hamming, FFT 512, 26 filter Mel, 13 koefisien
Vektor per rekaman: buang hening (-30 dB), mean 13 MFCC di segmen awal/tengah/akhir + std = 52 fitur

## Seleksi fitur
Batas korelasi redundansi |r| > {m['batas']}
Fitur dibuang (redundan): {', '.join(F.NAMA_FITUR[i] for i in m['dibuang']) or '-'}
Fitur minimum (toleransi {m['toleransi']}%): {len(m['fitur_idx'])} fitur -> {', '.join(F.NAMA_FITUR[i] for i in m['fitur_idx'])}

## Model
SVM kernel {m['kernel']}, C = {m['C']}
Akurasi uji: {m['akurasi_uji']*100:.2f}%

## Perbandingan model
{m['banding'].round(3).to_string(index=False)}

## Confusion matrix (baris = sebenarnya, kolom = prediksi)
{pd.DataFrame(m['cm'], index=m['kelas'], columns=m['kelas']).to_string()}

Catatan: prototipe indikatif untuk pembelajaran, bukan sertifikasi alat.
"""
    st.code(teks, language="markdown")
    st.download_button("⬇️ Unduh laporan (.md)", teks, "laporan_26_20.md")
    st.download_button("⬇️ Unduh tabel perbandingan (.csv)", m["banding"].to_csv(index=False), "perbandingan_model.csv")


# ----------------------------------------------------------------------
# MENU
# ----------------------------------------------------------------------
MENU = {
    "🏠 Beranda": halaman_beranda,
    "📂 Dataset": halaman_dataset,
    "🔊 Analisis Audio": halaman_analisis,
    "🧮 Perhitungan Manual": halaman_manual,
    "🤖 Latih & Seleksi Fitur": halaman_latih,
    "🎯 Prediksi": halaman_prediksi,
    "📄 Laporan": halaman_laporan,
}
with st.sidebar:
    st.markdown("## 🎙️ Proyek Matematika 3")
    st.caption("Klasifikasi perintah suara")
    pilihan = st.radio("Menu", list(MENU.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("MFCC + Korelasi/Importance + SVM\n\nMatematika 3 · D4 Teknik Elektronika")
MENU[pilihan]()
