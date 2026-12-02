"""
ambil_dataset.py
----------------
Mengunduh dataset Google Speech Commands v0.02 (file .tar.gz ~2,3 GB) lalu
HANYA mengekstrak sebagian kelas dan sebagian file, supaya ringan di laptop.

Cara pakai (di terminal, dari folder aplikasi):
    python ambil_dataset.py                 # default: on off up down stop go, 150 file/kelas
    python ambil_dataset.py --per-kelas 300 --kelas on off stop

Hasilnya disimpan ke folder  data/<nama_kelas>/*.wav
Folder data/ inilah yang dibaca oleh aplikasi Streamlit.
Catatan: file tetap diunduh utuh (streaming), tetapi yang disimpan ke disk hanya subset.
"""
import argparse, os, tarfile, urllib.request

URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"

p = argparse.ArgumentParser()
p.add_argument("--kelas", nargs="+", default=["on", "off", "up", "down", "stop", "go"])
p.add_argument("--per-kelas", type=int, default=150)
p.add_argument("--keluaran", default="data")
a = p.parse_args()

hitung = {k: 0 for k in a.kelas}
print("Mengunduh (streaming) dari", URL)
with urllib.request.urlopen(URL) as resp:
    # mode 'r|gz' = baca berurutan tanpa menyimpan arsip ke disk
    with tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for anggota in tar:
            if not anggota.isfile() or not anggota.name.endswith(".wav"):
                continue
            bagian = anggota.name.lstrip("./").split("/")
            if len(bagian) != 2:
                continue
            kelas, nama = bagian
            if kelas in hitung and hitung[kelas] < a.per_kelas:
                os.makedirs(os.path.join(a.keluaran, kelas), exist_ok=True)
                with open(os.path.join(a.keluaran, kelas, nama), "wb") as f:
                    f.write(tar.extractfile(anggota).read())
                hitung[kelas] += 1
                if sum(hitung.values()) % 100 == 0:
                    print("  terkumpul:", hitung)
            if all(v >= a.per_kelas for v in hitung.values()):
                break   # semua kelas sudah cukup, berhenti lebih awal
print("Selesai:", hitung)
