# IS794 Deep Learning — Tugas Akhir

Klasifikasi asal wilayah musik tradisional Indonesia ke dalam 7 klaster pulau (`Unified_Pulau`) menggunakan fitur **6-Channel MFCC** dan arsitektur **`MusicECAPA1D`** (Multi-Scale SE-Res2Net-1D + Attentive Statistics Pooling).

## Struktur Direktori

```text
Tugas_Akhir/
├── README.md
├── app.py                             # Aplikasi Streamlit untuk inferensi audio
├── requirements.txt                   # Dependensi Python untuk Streamlit Cloud
├── packages.txt                       # Dependensi sistem (ffmpeg, libsndfile1)
├── .gitignore                         # Mengecualikan cache besar (*.npy) dari GitHub
├── .streamlit/
│   └── config.toml                    # Konfigurasi UI & batas upload Streamlit
├── notebooks/
│   ├── IS794_CL_Kelompok_06_EDA.ipynb     # Exploratory Data Analysis (EDA) dataset
│   └── IS794_CL_Kelompok_06_ECAPA1D_MFCC.ipynb
├── outputs/
│   └── ecapa1d_notebook/              # Model checkpoint (best_music_ecapa1d.pt) & evaluasi
├── docs/
│   ├── IS794_CL_00000108336_ChristianZoeBeruTena_Final_Report.docx
│   └── references/
│       ├── daftar_jurnal_musik_daerah_indonesia.md
│       └── daftar_jurnal_musik_daerah_indonesia_5_tahun.md
├── cnn_mfcc_baseline/                 # Shared mfcc_cache (.npy, di-ignore Git)
│   └── mfcc_cache/
├── autoresearch_cnn_mfcc/             # Eksperimen otonom (Git repository terpisah)
└── archive/                           # File/template lama yang tidak dipakai lagi
    ├── cnn_mfcc_baseline_legacy/
    └── templates/
```

## Menjalankan & Deploy Streamlit

- **Lokal:**
  ```bash
  streamlit run app.py
  ```
- **Streamlit Community Cloud:**
  1. Push repository ini ke GitHub (`.gitignore` sudah mengecualikan `cnn_mfcc_baseline/mfcc_cache/*.npy`, sedangkan `outputs/ecapa1d_notebook/best_music_ecapa1d.pt` ikut terunggah).
  2. Di Streamlit Community Cloud, pilih repository, branch, dan main file path `app.py`.
