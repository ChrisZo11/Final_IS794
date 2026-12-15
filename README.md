# Optimisasi Convolutional Neural Network (CNN) Berbasis Fitur MFCC untuk Klasifikasi Asal Wilayah Musik Tradisional Indonesia (7 Klaster Pulau)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
![Dataset](https://img.shields.io/badge/Dataset-Unified__Pulau-4B8B8B)
![Status](https://img.shields.io/badge/Status-Final_Project-2ea44f)

**Final Project IS794 Deep Learning — Kelompok 06 (IS 794-CL), Odd Semester 2026/2027**  
Program Studi Sistem Informasi, Universitas Multimedia Nusantara

---

## Daftar Isi

- [📋 Ikhtisar Proyek](#-ikhtisar-proyek)
- [🎯 Kontribusi Utama](#-kontribusi-utama)
- [🧭 Arsitektur dan Alur Penelitian](#-arsitektur-dan-alur-penelitian)
- [🚀 Instalasi](#-instalasi)
- [📊 Persiapan Dataset](#-persiapan-dataset)
- [🏋️ Pelatihan](#-pelatihan)
- [📈 Hasil](#-hasil)
- [🏗️ Struktur Proyek](#-struktur-proyek)
- [📝 Sitasi](#-sitasi)
- [🙏 Ucapan Terima Kasih](#-ucapan-terima-kasih)
- [📧 Kontak](#-kontak)
- [📜 Lisensi](#-lisensi)

---

## 📋 Ikhtisar Proyek

Indonesia memiliki tradisi musik daerah dari 38 provinsi, mulai dari gamelan di Jawa dan Bali, angklung di Jawa Barat, sasando di Nusa Tenggara Timur, hingga tifa di Maluku dan Papua. Sebagian besar arsip audio publik di internet belum tertata karena diunggah tanpa keterangan daerah asal yang jelas. Pengelompokan manual membutuhkan waktu lama dan rentan terhadap perbedaan penilaian antar-pendengar, terutama untuk wilayah bertetangga yang memiliki kemiripan warna instrumen, pola irama, atau gaya vokal.

Studi ini menyempurnakan pendekatan CNN + MFCC untuk mengklasifikasikan musik tradisional Indonesia ke dalam **tujuh klaster pulau**: Sumatera, Jawa, Kalimantan, Sulawesi, Bali & Nusa Tenggara, Maluku, dan Papua. Proyek dimulai dari replikasi baseline **Luis & Rokhman (2022)** yang hanya tertahan di **61,80% Macro-F1** pada korpus ini, lalu dioptimalkan secara bertahap melalui lima tahap perbaikan hingga menghasilkan arsitektur **`MusicECAPA1D`** (Multi-Scale SE-Res2Net-1D + Attentive Statistics Pooling).

| Aspek | Ringkasan |
|-------|-----------|
| **Dataset** | `Unified_Pulau` — 1.221 lagu unik, 61.816 segmen 5 detik, 85,86 jam audio, 38 provinsi |
| **Fitur** | 6-Channel MFCC: `[MFCC, Δ, Δ²]` × (Global-Std + Per-Chunk CMVN) = 120 fitur cepstral |
| **Arsitektur** | `MusicECAPA1D` — ECAPA-TDNN / Multi-Scale SE-Res2Net-1D + ASP, 1.306.855 parameter (4,99 MB FP32) |
| **Metrik utama** | Song-Level Macro-F1 (majority vote / modus per `song_id`) |
| **Hasil** | Val: **90,59%** Macro-F1 / **90,71%** Acc — Held-Out Test: **91,59%** Macro-F1 / **91,40%** Acc |
| **Efisiensi** | 0,71 GB peak VRAM (RTX 2050 4 GB), pelatihan 15 epoch dalam 4,63 menit, inferensi CPU 0,18–0,29 detik/lagu |
| **Target** | Song-Level Macro-F1 > 80% dan VRAM < 3,5 GB — keduanya terlampaui |

Model final tersedia sebagai checkpoint `best_music_ecapa1d.pt` dan dibungkus menjadi aplikasi web klasifikasi berbasis Streamlit (`app.py`).

### Fitur Utama

- **Representasi 6-Channel Cepstral (`CepstralTransform`)**: memperluas MFCC mentah `(20 × 157)` menjadi tensor `(6 × 20 × 157)` dengan Delta/Delta-Delta untuk dinamika spektral, Global-Std khusus statistik `X_train`, dan Per-Chunk CMVN untuk meredam bias rekaman.
- **Arsitektur CNN 1D Multi-Skala (`MusicECAPA1D`)**: memproses 120 kanal cepstral secara paralel dengan tiga blok `SERes2Block1D` berdilasi 2, 3, 4, modul atensi `SE1D`, agregasi multi-layer `MFA`, dan `AttentiveStatsPool`.
- **Evaluasi Song-Level Majority Vote**: prediksi segmen 5 detik diagregasi dengan modus per `song_id` mengikuti protokol Luis & Rokhman (2022, Sec. 2.5), sehingga evaluasi mencerminkan prediksi lagu penuh.
- **Checkpoint Portabel Tanpa Training-Serving Skew**: statistik normalisasi `CepstralTransform` disimpan sebagai *registered buffers* di dalam `state_dict`, bersama bobot model dan pemetaan 7 klaster pulau.
- **Ringan dan Cepat**: hanya 1.306.855 parameter, berjalan nyaman di GPU laptop 4 GB VRAM, dan mampu menginferensi satu lagu pada CPU dalam 0,18–0,29 detik.
- **Siap Demonstrasi**: aplikasi Streamlit menerima `.wav`, `.mp3`, `.m4a`, `.ogg`, dan `.flac`, menampilkan prediksi klaster pulau, grafik probabilitas, tabel vote per pulau, dan visualisasi 6-channel MFCC.

---

## 🎯 Kontribusi Utama

1. **Klasifikasi 38 Provinsi ke 7 Klaster Pulau**: korpus `Unified_Pulau` menghimpun 1.221 lagu unik dari seluruh 38 provinsi Indonesia, melampaui cakupan 7–10 provinsi pada studi terdahulu.
2. **Transisi Terstruktur dari CNN 2D ke CNN 1D Multi-Skala**: menguji secara empiris bahwa CNN 1D berbasis ECAPA-TDNN lebih sesuai untuk koefisien MFCC yang ortogonal akibat DCT-II dibanding CNN 2D ortodoks, dengan kenaikan Song-Level Macro-F1 **+29,07 poin persentase** selama tahap eksplorasi (61,80% → 90,87% pada Validation) dan **+28,79 poin persentase** pada run deterministik 15 epoch (90,59% Val / 91,59% Test).
3. **Feature Engineering 6-Channel MFCC**: mengombinasikan Delta, Delta-Delta, Global-Std (statistik khusus data latih berpresisi `float64`), dan Per-Chunk CMVN dalam satu modul PyTorch `nn.Module` yang dapat dipindahkan bersama checkpoint.
4. **Regularisasi Terkalibrasi**: kombinasi Mixup (`α = 0,3`, `p = 0,6`) pada 88% langkah awal, jadwal 12% *Cooldown* tanpa Mixup, Label Smoothing (`0,08`), dan weight decay (`1e-3`) menurunkan *overconfidence* dan menstabilkan validasi loss.
5. **Efisiensi Sumber Daya**: penggantian tahap 2D ke 1D menurunkan puncak VRAM 64% (1,97 GB → 0,71 GB), sehingga model dapat dilatih dan di-deploy pada perangkat kelas pemula.
6. **Implementasi Siap Pakai**: notebook pelatihan deterministik (seed 42, 15 epoch, 4.215 langkah), laporan akhir, dataset referensi, dan aplikasi web Streamlit yang sudah diuji dengan inferensi audio mentah.

---

## 🧭 Arsitektur dan Alur Penelitian

Penelitian mengikuti kerangka **CRISP-DM** (Chapman dkk., 2000) dalam enam fase berurutan dengan siklus umpan balik iteratif Data Preparation ↔ Modeling ↔ Evaluation.

<p align="center">
  <img src="docs/figures/crisp_dm_framework.png" alt="Kerangka penelitian CRISP-DM" width="900">
</p>

<p align="center"><em>Gambar 1. Kerangka penelitian enam fase berbasis CRISP-DM untuk optimisasi CNN-MFCC musik tradisional Indonesia.</em></p>

### Alur Pipeline

```text
Audio YouTube (.m4a, 38 provinsi)
        │  standardisasi 16 kHz mono WAV, potong 5 dtk (80.000 sampel)
        ▼
Unified_Pulau: 1.221 lagu → 61.816 segmen (split 80:10:10 per segmen)
        │  torchaudio MFCC: n_mfcc=20, n_fft=2048, hop=512, n_mels=128,
        │  DCT-II ortho, Slaney  →  (20 × 157)
        ▼
CepstralTransform: [MFCC, Δ, Δ²]  →  Global-Std  +  Per-Chunk CMVN
        │  →  (6, 20, 157)  →  reshape  (120, 157)
        ▼
MusicECAPA1D: Stem Conv1d(120→256, k=5, s=2)
              → 3× SERes2Block1D (scale=4, k=3, dilasi 2/3/4, SE1D r=8)
              → MFA concat 768→384  →  AttentiveStatsPool (384→768)
              → Classifier Head (BN → Drop 0,3 → FC 256 → SiLU → Drop 0,2 → FC 7)
        ▼
Chunk probabilities  →  modus per song_id  →  prediksi 7 klaster pulau
```

### Spesifikasi Model `MusicECAPA1D`

| Blok / Lapisan | Spesifikasi Operasi | Dimensi Output | Peran |
|---|---|---|---|
| Input `CepstralTransform` | 6 kanal `[MFCC, Δ, Δ²]` (Global-Std + Per-Chunk CMVN) | `(B, 6, 20, 157)` | Spektrum, kecepatan, akselerasi |
| Reshape 1D | Gabung dimensi kanal & cepstral (`6 × 20 = 120`) | `(B, 120, 157)` | 120 fitur cepstral sebagai kanal 1D |
| Stem (Conv1d + BN + SiLU) | `Conv1d(120→256, k=5, s=2, pad=2, bias=False)` | `(B, 256, 79)` | Downsampling & proyeksi temporal |
| `SERes2Block1D` #1 (`h1`) | `scale=4` (width=64), `k=3`, dilasi=2, SE1D(r=8), residual | `(B, 256, 79)` | Pola mikro lokal (frasa nada pendek) |
| `SERes2Block1D` #2 (`h2`) | `scale=4`, `k=3`, dilasi=3, SE1D(r=8), residual | `(B, 256, 79)` | Pola ritmik & melodi jangka menengah |
| `SERes2Block1D` #3 (`h3`) | `scale=4`, `k=3`, dilasi=4, SE1D(r=8), residual | `(B, 256, 79)` | Konteks ansambel jangka panjang |
| MFA | `Concat[h1, h2, h3]` (768) → Conv1d(k=1) + BN + SiLU | `(B, 384, 79)` | Gabung representasi multi-skala |
| `AttentiveStatsPool` | `Conv1d(384→128) → Tanh → Conv1d(128→384) → Softmax` | `(B, 768)` | Agregasi mean & std berbobot frame khas |
| Classifier Head | `BN(768) → Drop(0,30) → FC(256)+SiLU → Drop(0,20) → FC(7)` | `(B, 7)` | Probabilitas 7 klaster pulau |

**Total parameter terlatih:** 1.306.855 (± 4,99 MB FP32). **Peak VRAM:** 727,97 MB (0,71 GB).

<p align="center">
  <img src="docs/figures/music_ecapa1d_architecture.png" alt="Diagram arsitektur MusicECAPA1D" width="900">
</p>

<p align="center"><em>Gambar 2. Diagram arsitektur CNN 1D multi-skala MusicECAPA1D beserta dimensi tensor setiap blok.</em></p>

### Tahap Optimisasi (Baseline → Model Final)

| Tahap | Inovasi Kunci | Val Song Macro-F1 | Val Song Acc | Peak VRAM |
|---|---|---|---|---|
| Baseline (Luis & Rokhman 2022) | Replikasi CNN 2D 3-lapis + MFCC polos (446.503 param) | 61,80% | 63,64% | 0,19 GB |
| Tahap 1 — Modernisasi CNN 2D | Normalisasi per-MFCC, BN+SiLU+AvgMaxPool, Cosine AdamW, AMP | 83,02% | 83,33% | 0,70 GB |
| Tahap 2 — Fitur 7-Kanal | 6-ch (Global-Std + CMVN + Δ, Δ²) + 1-ch CoordConv 2D | 83,53% | 84,04% | 0,72 GB |
| Tahap 3 — SE-ResNet2D + ASP | Blok residual 2D + Squeeze-and-Excitation + ASP (bs=256) | 89,97% | 90,30% | 1,97 GB |
| Tahap 4 — Regularisasi & Tuning BS | Mixup + Label Smoothing 0,08 + Cooldown; bs 256→176 | 90,29% | 90,10% | 1,16 GB |
| Tahap 5 — MusicECAPA1D (180 dtk) | CNN 1D SE-Res2Net (120 fitur, tanpa CoordConv) + MFA + ASP | 90,87% | 91,21% | 0,71 GB |
| **Model Final (15 Epoch) — Val** | Pelatihan deterministik penuh, N=990 lagu | **90,59%** | **90,71%** | 0,71 GB |
| **Model Final (15 Epoch) — Test** | Evaluasi akhir pada held-out test (tidak dipakai saat pelatihan & pemilihan checkpoint), N=988 lagu | **91,59%** | **91,40%** | 0,71 GB |

<p align="center">
  <img src="outputs/ecapa1d_notebook/benchmark_progression.png" alt="Progresi benchmark" width="800">
</p>

<p align="center"><em>Gambar 3. Progresi Song-Level Macro-F1 dan efisiensi peak VRAM dari baseline hingga model final.</em></p>

---

## 🚀 Instalasi

### Kebutuhan Sistem

- Python 3.10+
- PyTorch 2.x (`torch`, `torchaudio`); CUDA 12.x disarankan untuk pelatihan, inferensi dapat berjalan di CPU
- FFmpeg dan `libsndfile1` (dibutuhkan untuk membaca beragam format audio)
- Streamlit untuk aplikasi web

### Setup

1. Clone repositori:

```bash
git clone https://github.com/ChrisZo11/Final_IS794.git
cd Final_IS794
```

2. Buat dan aktifkan environment (conda atau venv):

```bash
conda create -n deeplearning python=3.10
conda activate deeplearning
```

3. Pasang dependensi:

```bash
pip install -r requirements.txt
pip install scikit-learn seaborn   # tambahan untuk notebook EDA & evaluasi
```

Pada Linux/Streamlit Cloud, dependensi sistem tercantum di `packages.txt` (`ffmpeg`, `libsndfile1`).

4. Jalankan aplikasi Streamlit secara lokal:

```bash
streamlit run app.py
```

### Deployment Streamlit Community Cloud

1. Push repositori ke GitHub. Berkas `.gitignore` sudah mengecualikan cache besar `cnn_mfcc_baseline/mfcc_cache/*.npy`, sedangkan checkpoint `outputs/ecapa1d_notebook/best_music_ecapa1d.pt` dan `evaluation_summary.json` ikut terunggah.
2. Di Streamlit Community Cloud, pilih repositori, branch `main`, dan main file path `app.py`.
3. Aplikasi publik: **[STREAMLIT_APP_URL]** *(placeholder — isi dengan URL aplikasi setelah deploy)*.

---

## 📊 Persiapan Dataset

### Unified_Pulau

Korpus `Unified_Pulau` dikumpulkan dan dikurasi dari rekaman audio publik YouTube untuk mewakili tradisi musik seluruh 38 provinsi Indonesia. Rekaman dengan aransemen modern berlebihan (remix, koplo), lagu anak populer, medley, dan rekaman bernarasi disisihkan agar karakter vokal serta instrumen aslinya terjaga. Seluruh berkas sumber `.m4a` distandardisasi menjadi audio **16 kHz mono WAV float32** lalu dipotong menjadi segmen tetap **5,0 detik (80.000 sampel)**.

| Properti | Nilai |
|---|---|
| Nama dataset | `Unified_Pulau` |
| Sumber | Rekaman audio publik YouTube, dikurasi manual oleh tim |
| Cakupan | 38 provinsi → 7 klaster pulau |
| Jumlah lagu unik | 1.221 lagu |
| Jumlah segmen | 61.816 segmen @ 5 detik |
| Total durasi | 85,86 jam |
| Format | WAV, 16 kHz, mono, float32, 80.000 sampel/segmen |
| Integritas | 0 berkas korup; 976 segmen (1,58%) ber-zero-padding di akhir lagu |
| Link dataset | **[DATASET_LINK]** *(placeholder — isi dengan tautan repositori dataset)* |

#### Sebaran Klaster Pulau

| Klaster Pulau | Provinsi | Lagu Unik | Total Segmen | Train: Segmen (Lagu) | Val: Segmen (Lagu) | Test: Segmen (Lagu) | Bobot Invers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bali & Nusa Tenggara | 3 | 123 | 6.224 | 4.968 (85) | 628 (99) | 628 (100) | 1,42× |
| Jawa | 6 | 233 | 11.789 | 9.445 (163) | 1.172 (189) | 1.172 (188) | 0,75× |
| Kalimantan | 5 | 149 | 7.407 | 5.897 (103) | 755 (123) | 755 (121) | 1,20× |
| Maluku | 2 | 68 | 3.325 | 2.623 (46) | 351 (55) | 351 (56) | 2,69× |
| Papua | 6 | 134 | 6.746 | 5.370 (92) | 688 (107) | 688 (109) | 1,32× |
| Sulawesi | 6 | 174 | 8.934 | 7.176 (122) | 879 (141) | 879 (140) | 0,98× |
| Sumatera | 10 | 340 | 17.391 | 13.955 (238) | 1.718 (276) | 1.718 (274) | 0,51× |
| **Total** | **38** | **1.221** | **61.816** | **49.434 (849)** | **6.191 (990)** | **6.191 (988)** | — |

Partisi split dilakukan secara terstratifikasi per segmen dengan rasio **80% : 10% : 10%**, mengikuti protokol segmentasi Luis & Rokhman (2022). Karena pembagian dilakukan di tingkat segmen 5 detik, satu `song_id` dapat menyumbang segmen ke lebih dari satu split (847 lagu muncul di lebih dari satu split), sehingga nomor lagu per split (849/990/988) bukanlah partisi lagu yang saling lepas. Evaluasi akhir tetap dihitung di tingkat lagu dengan **majority vote (modus)** atas seluruh segmen milik `song_id` pada split yang dievaluasi.

Temuan EDA yang memandu pemodelan: ketimpangan kelas 5,32× (Sumatera 13.955 segmen latih vs Maluku 2.623 segmen latih), panjang lagu bimodal (14–75 segmen, rata-rata 50,63 segmen/lagu), dan rentang dinamis MFCC mentah yang lebar (Train `[-559,4; 253,6]`, std 44,70).

<p align="center">
  <img src="outputs/ecapa1d_notebook/eda_class_distribution.png" alt="Distribusi kelas EDA" width="850">
</p>

<p align="center"><em>Gambar 4. Distribusi jumlah lagu unik dan jumlah segmen per klaster pulau pada ketiga split.</em></p>

### Download dan Struktur Direktori

**Link dataset:** **[DATASET_LINK]** *(placeholder)*

Setelah diunduh, organisasi berkas yang diharapkan:

```text
Data/
└── Unified_Pulau/
    ├── metadata.csv              # chunk_path, song_id, original_file, provinsi,
    │                             # label, split, start_sec, padded
    ├── class_weights.json        # bobot kelas invers per klaster pulau
    ├── song_split.csv
    ├── corrupt_files.log
    ├── train/
    │   ├── Bali_Nusa_Tenggara/*.wav
    │   ├── Jawa/*.wav
    │   ├── Kalimantan/*.wav
    │   ├── Maluku/*.wav
    │   ├── Papua/*.wav
    │   ├── Sulawesi/*.wav
    │   └── Sumatera/*.wav
    ├── val/   (struktur sama)
    └── test/  (struktur sama)
```

Cache fitur MFCC (opsional, akan diekstrak otomatis bila tidak ada) disimpan di:

```text
cnn_mfcc_baseline/
└── mfcc_cache/
    ├── X_train.npy  (49434, 20, 157) float32    y_train.npy
    ├── X_val.npy    (6191, 20, 157)  float32    y_val.npy
    ├── X_test.npy   (6191, 20, 157)  float32    y_test.npy
    └── songs_train.npy / songs_val.npy / songs_test.npy
```

> **Catatan path:** notebook memakai path absolut Windows di `Paths.resolve()` (notebook ECAPA1D) dan `DATA_ROOT` (notebook EDA) yang mengarah ke folder `Final_Project/Data`. Sesuaikan variabel tersebut bila lokasi dataset berbeda.

---

## 🏋️ Pelatihan

Pelatihan penuh dilakukan melalui notebook `notebooks/IS794_CL_Kelompok_06_ECAPA1D_MFCC.ipynb` (Section 1–5 untuk pelatihan, Section 6–8 untuk kurva dan evaluasi, Section 9 untuk inferensi).

```bash
jupyter notebook notebooks/IS794_CL_Kelompok_06_ECAPA1D_MFCC.ipynb
# jalankan seluruh cell dari atas ke bawah (Restart & Run All)
```

### Konfigurasi Pelatihan

| Aspek | Nilai & Keterangan |
|---|---|
| Reproducibility & hardware | `seed = 42`; `torch.backends.cudnn.benchmark = False`; FP16 AMP CUDA |
| Epoch & batch | `epochs = 15` (4.215 langkah); `batch_size = 176` (train), `128` (eval) |
| Optimizer & LR | AdamW, `lr = 2,5e-3` → `min_lr = 2,5e-5`, warmup 5% langkah + Cosine Decay |
| Regularisasi & loss | `weight_decay = 1e-3`; `label_smoothing = 0,08`; gradient clipping `5,0` |
| Augmentasi | Mixup (`α = 0,3`, `prob = 0,6`) pada 88% langkah awal; 12% *Cooldown* tanpa Mixup |
| Seleksi checkpoint | `val_song_f1_macro` tertinggi pada split Validation (tercapai di **Epoch 12**) |
| Fitur audio | 16 kHz, segmen 5,0 dtk, `n_mfcc=20`, `n_fft=2048`, `hop=512`, `n_mels=128` |

### Riwayat Pelatihan (Epoch Representatif)

| Epoch | Fase | LR | Train Loss | Train Acc | Val Loss | Val Song Acc | Val Song F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Mixup | 2,50e-03 | 1,4832 | 43,21% | 1,5420 | 62,83% | 59,78% |
| 3 | Mixup | 2,35e-03 | 0,9377 | 64,10% | 1,1915 | 88,79% | 87,72% |
| 7 | Mixup | 1,50e-03 | 0,7180 | 75,02% | 1,1148 | 89,90% | 89,59% |
| **12** | **Mixup** | **2,87e-04** | **0,6379** | **77,07%** | **1,0506** | **90,71%** | **90,59%** |
| 15 | Cooldown | 2,50e-05 | 0,4082 | 99,98% | 1,0506 | 90,30% | 90,06% |

Target minimal Song-Level Macro-F1 80% sudah terlampaui sejak Epoch ke-3. Saat fase Cooldown melepas Mixup, Train Accuracy melonjak ke 99,98% sementara Val Song F1 turun tipis ke 90,06%; mekanisme seleksi checkpoint mempertahankan bobot Epoch ke-12 sebagai model final.

### Waktu & Perangkat

Pelatihan penuh 15 epoch dijalankan pada **NVIDIA GeForce RTX 2050 Laptop (4 GB VRAM)** dan selesai dalam **278,02 detik (4,63 menit)**, rata-rata ±18,5 detik/epoch, dengan puncak VRAM **727,97 MB**.

### Eksperimen Otonom (`autoresearch_cnn_mfcc`)

Direktori `autoresearch_cnn_mfcc/` berisi adaptasi [karpathy/autoresearch](https://github.com/karpathy/autoresearch) yang dipakai untuk menemukan arsitektur model terbaik (Exp 1–15, tercatat di `results.tsv`). `prepare.py` berisi loader cache dan harness evaluasi yang tidak diubah; `train.py` dioptimasi oleh agent; `program.md` berisi instruksi loop eksperimen. Direktori ini di-ignore oleh Git utama dan berdiri sebagai repositori terpisah.

---

## 📈 Hasil

### Metrik Evaluasi Resmi (Song-Level Modus)

| Split (Song-Level) | Jml Lagu | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | CE Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 990 | 90,71% | 93,46% | 88,42% | 90,59% | 90,70% | 1,0506 |
| **Held-Out Test** | **988** | **91,40%** | **93,91%** | **89,75%** | **91,59%** | **91,42%** | **0,9771** |

Performa ketujuh klaster pulau melampaui target 80% dengan rentang F1 Held-Out Test **89,86%–93,65%**. Selisih tipis Macro-F1 (91,59%) dan Weighted-F1 (91,42%) menunjukkan kinerja yang merata di kelas mayoritas dan minoritas.

<p align="center">
  <img src="outputs/ecapa1d_notebook/training_curves.png" alt="Kurva pelatihan" width="850">
</p>

<p align="center"><em>Gambar 5. Kurva train vs validation loss serta perkembangan akurasi dan Song-Level Macro-F1 per epoch, dengan penanda Best Epoch (12) dan fase Mixup Cooldown.</em></p>

### Performa per Klaster Pulau (Held-Out Test, Song-Level)

| Klaster Pulau | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Bali & Nusa Tenggara | 94,85% | 92,00% | 93,40% | 100 |
| Jawa | 93,16% | 94,15% | **93,65%** | 188 |
| Kalimantan | 96,23% | 84,30% | 89,87% | 121 |
| Maluku | **97,96%** | 85,71% | 91,43% | 56 |
| Papua | 96,94% | 87,16% | 91,79% | 109 |
| Sulawesi | 94,62% | 87,86% | 91,11% | 140 |
| Sumatera | 83,65% | **97,08%** | 89,86% | 274 |

Kelas minoritas Maluku mencatat precision tertinggi (48 dari 49 prediksi Maluku tepat), sementara Sumatera mencatat recall tertinggi (266 dari 274 lagu). Di tingkat segmen 5 detik (sebelum agregasi), Held-Out Test mencatat Accuracy 66,97% dan Macro-F1 65,49% — menunjukkan majority vote tingkat lagu memberi kenaikan besar (+24,43 pp akurasi).

<p align="center">
  <img src="outputs/ecapa1d_notebook/per_class_f1_comparison.png" alt="F1 per kelas" width="800">
</p>

<p align="center"><em>Gambar 6. Perbandingan F1-Score Song-Level per klaster pulau pada Validation dan Held-Out Test terhadap target minimal 80%.</em></p>

<p align="center">
  <img src="outputs/ecapa1d_notebook/confusion_matrix_song_val_test.png" alt="Confusion matrix song-level" width="850">
</p>

<p align="center"><em>Gambar 7. Matriks konfusi Song-Level (Modus) pada Validation (N=990) dan Held-Out Test (N=988).</em></p>

### Analisis Kesalahan

Dari 988 lagu Held-Out Test, model menebak tepat 903 lagu dan keliru pada 85 lagu (8,60%).

| Pulau Sebenarnya | Pulau Prediksi | Jumlah Lagu Keliru | Porsi dari Kelas Asal |
|---|---|---:|---:|
| Sulawesi | Sumatera | 17 | 12,14% |
| Papua | Sumatera | 10 | 9,17% |
| Jawa | Sumatera | 9 | 4,79% |
| Kalimantan | Jawa | 6 | 4,96% |
| Kalimantan | Sumatera | 6 | 4,96% |

Empat dari lima pasangan kesalahan terbesar mengarah ke **Sumatera** (*majority-class gravity*): Sumatera menyumbang 28,2% segmen latih dari 10 provinsi, sehingga Recall-nya tertinggi (97,08%) tetapi Precision-nya terendah (83,65%).

### Benchmark terhadap Studi Terdahulu

| Penelitian / Model | Arsitektur & Kapasitas | Dataset & Skala Tugas | Accuracy | Macro-F1 |
|---|---|---|---:|---:|
| Luis & Rokhman (2022) — replikasi baseline | CNN 2D (446.503 param) | `Unified_Pulau` (7 pulau, Val) | 63,64% | 61,80% |
| Giri & Radhitya (2023) | SVM RBF (67 fitur) | IRSD (500 lagu, 10 prov) | 73,00% | — |
| Sentana (2026) | ConvLSTM + MFCC/Chroma | Gamelan Bali (5 kelas) | 75,00% | — |
| Mahardhika dkk. (2023) | PCC-LDA + K-NN | IRSD (500 lagu, 10 prov) | 84,70% | — |
| Nengsih dkk. (2026) | CNN ringan + MFCC | 4 alat musik tradisional | 85,71% | 85% |
| **Model ini (`MusicECAPA1D`)** | CNN 1D ECAPA-TDNN (1,31M param) | `Unified_Pulau` (38 prov → 7 pulau) | **90,71% Val / 91,40% Test** | **90,59% Val / 91,59% Test** |

Perbandingan lintas dataset dipengaruhi perbedaan jumlah kelas, protokol split, dan komposisi korpus. Namun pada korpus dan split Validation yang sama, replikasi baseline Luis & Rokhman (2022) menunjukkan bahwa perbaikan representasi cepstral dan arsitektur CNN 1D multi-skala menaikkan Song-Level Macro-F1 sebesar **+28,79 poin persentase**.

### Implementasi Deployment

Aplikasi web `app.py` memuat `best_music_ecapa1d.pt` (5,05 MB, memuat bobot 1.306.855 parameter, konfigurasi fitur audio, pemetaan 7 pulau, dan statistik normalisasi `CepstralTransform`) serta `evaluation_summary.json`. Pengguna dapat mengunggah audio `.wav`, `.mp3`, `.m4a`, `.ogg`, atau `.flac`; penggeser *stride* antar-chunk tersedia dari 2,5 hingga 5,0 detik. Keluaran mencakup prediksi klaster pulau berbasis majority vote, rata-rata probabilitas, durasi dan jumlah chunk, grafik batang probabilitas 7 pulau, tabel vote per pulau, dan panel visualisasi 6-channel MFCC pada chunk pertama.

<p align="center">
  <img src="docs/figures/streamlit_app.png" alt="Tampilan aplikasi Streamlit" width="850">
</p>

<p align="center"><em>Gambar 8. Tampilan utama aplikasi Streamlit: sidebar informasi model, unggah audio, hasil prediksi (Papua 92,06%), dan grafik probabilitas 7 klaster pulau.</em></p>

### Keterbatasan

- Ketimpangan kelas 5,32× memicu bias prediksi ke Sumatera (Precision 83,65%).
- Kesenjangan akurasi segmen (66,97%) vs lagu (91,40%) menunjukkan segmen tunggal yang didominasi hening, intro, atau perkusi lintas daerah masih sulit dibedakan hanya dengan fitur cepstral MFCC tanpa informasi harmonik seperti Chroma/CQT.
- Rekomendasi lanjutan: menambah keragaman rekaman kelas minoritas (Maluku 46 lagu latih, Bali/NT 85 lagu latih), mengeksplorasi fitur harmonik ringan atau augmentasi akustik terkalibrasi, dan mengekspor model ke ONNX/TorchScript untuk pengujian pada rekaman di luar korpus.

---

## 🏗️ Struktur Proyek

```text
Tugas_Akhir/
├── app.py                                  # Aplikasi Streamlit inferensi audio
├── requirements.txt                        # Dependensi Python (Streamlit Cloud)
├── packages.txt                            # Dependensi sistem (ffmpeg, libsndfile1)
├── .gitignore                              # Mengecualikan cache & repo autoresearch
├── .streamlit/
│   └── config.toml                         # Konfigurasi UI & batas upload
├── notebooks/
│   ├── IS794_CL_Kelompok_06_EDA.ipynb      # Exploratory Data Analysis dataset
│   └── IS794_CL_Kelompok_06_ECAPA1D_MFCC.ipynb  # Pelatihan, evaluasi & inferensi
├── outputs/
│   └── ecapa1d_notebook/
│       ├── best_music_ecapa1d.pt           # Checkpoint model (Epoch 12, 5,05 MB)
│       ├── evaluation_summary.json         # Ringkasan metrik Val & Test
│       ├── benchmark_progression.png
│       ├── confusion_matrix_song_val_test.png
│       ├── confusion_matrix_test_chunk.png
│       ├── eda_class_distribution.png
│       ├── mfcc_feature_visualization.png
│       ├── per_class_f1_comparison.png
│       └── training_curves.png
├── docs/
│   ├── IS794_CL_00000108336_ChristianZoeBeruTena_Final_Report.docx
│   ├── IS794_CL_00000108336_ChristianZoeBeruTena_Final_Report.pdf
│   ├── figures/                            # Gambar yang dirujuk README
│   └── references/
│       └── daftar_jurnal_musik_daerah_indonesia_5_tahun.md
├── cnn_mfcc_baseline/
│   └── mfcc_cache/                         # Cache MFCC .npy (di-ignore Git)
├── autoresearch_cnn_mfcc/                  # Eksperimen otonom (repo terpisah, di-ignore Git)
└── archive/
    ├── cnn_mfcc_baseline_legacy/           # Baseline CNN+MFCC Luis & Rokhman (2022)
    └── templates/                          # Template laporan
```

### Laporan Lengkap

Laporan akhir mencakup metodologi CRISP-DM lengkap, tabel hasil, gambar, dan lampiran deployment: [IS794_CL_00000108336_ChristianZoeBeruTena_Final_Report.pdf](docs/IS794_CL_00000108336_ChristianZoeBeruTena_Final_Report.pdf).

---

## 📝 Sitasi

Jika repositori ini bermanfaat untuk penelitian Anda, silakan sitasi proyek ini:

```bibtex
@misc{kelompok06is794_2026,
  author       = {Christian Zoe Beru Tena and Kelvin Alexander and Valentino Candako Hardi and
                  Alfonsus Ronaldy Hidayat and Bimo Sekti Mahardika},
  title        = {Optimisasi Convolutional Neural Network (CNN) Berbasis Fitur MFCC untuk
                  Klasifikasi Asal Wilayah Musik Tradisional Indonesia (7 Klaster Pulau)},
  year         = {2026},
  howpublished = {Final Project IS794 Deep Learning, Universitas Multimedia Nusantara},
  url          = {https://github.com/ChrisZo11/Final_IS794}
}
```

Studi acuan utama:

```bibtex
@article{luis2022traditional,
  author  = {Raymond Luis and Nur Rokhman},
  title   = {Traditional Music Regional Classification using Convolutional Neural Network (CNN)},
  journal = {Indonesian Journal of Computing and Cybernetics Systems (IJCCS)},
  volume  = {16},
  number  = {4},
  pages   = {379--388},
  year    = {2022},
  doi     = {10.22146/ijccs.73910}
}
```

Referensi arsitektur dan metode: Desplanques dkk. (2020, ECAPA-TDNN), Gao dkk. (2021, Res2Net), Hu dkk. (2018, SE Networks), Zhang dkk. (2018, mixup), Chapman dkk. (2000, CRISP-DM). Daftar lengkap 14 jurnal terverifikasi tersedia di [docs/references/daftar_jurnal_musik_daerah_indonesia_5_tahun.md](docs/references/daftar_jurnal_musik_daerah_indonesia_5_tahun.md).

---

## 🙏 Ucapan Terima Kasih

Proyek ini disusun sebagai Final Project mata kuliah IS794 Deep Learning, **Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN)**. Terima kasih kepada dosen pengampu dan asisten lab IS794 atas arahan dan dukungan selama pengerjaan, serta kepada penyedia arsip audio publik yang menjadi sumber korpus `Unified_Pulau`.

---

## 📧 Kontak

Tim Kelompok 06 — IS794-CL:

1. Christian Zoe Beru Tena — 00000108336
2. Kelvin Alexander — 00000106797
3. Valentino Candako Hardi — 00000107746
4. Alfonsus Ronaldy Hidayat — 00000112181
5. Bimo Sekti Mahardika — 00000126658

Untuk pertanyaan atau masalah:

- Buka *issue* di [GitHub Final_IS794](https://github.com/ChrisZo11/Final_IS794)
- Hubungi: christianzoeberutena@gmail.com

---

## 📜 Lisensi

Repositori ini dibuat untuk keperluan akademik mata kuliah IS794 Deep Learning. Belum terdapat berkas `LICENSE` di repositori; seluruh isi dilindungi hak cipta tim penyusun. Tambahkan berkas `LICENSE` (misalnya MIT) jika ingin membagikan proyek ini secara terbuka.
