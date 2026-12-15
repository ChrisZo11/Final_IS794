# Daftar Jurnal — Klasifikasi Musik Daerah Indonesia dengan Deep Learning (≤ 5 Tahun Terakhir)

Periode: **15 Desember 2021 – 14 Desember 2026** (≤ 5 tahun dari hari ini, 14 Desember 2026)
Total: **14 jurnal/prosiding** terverifikasi (Crossref + halaman jurnal/DOI asli)

> Jurnal 2021 dan 2019 dari daftar sebelumnya dikeluarkan karena di luar rentang 5 tahun:
> Wairata dkk. (Sebatik, 2021), Juwita & Endah (ICICoS 2019), Furqon dkk. (ICICoS 2019),
> Wijaya dkk. (ASTESJ 2021) — semuanya > 5 tahun.

## A. Berdasarkan daerah asal — paling relevan dengan topik

### 1. Traditional Music Regional Classification using Convolutional Neural Network (CNN)
- **Penulis:** Raymond Luis, Nur Rokhman (UGM)
- **Jurnal:** IJCCS, Vol. 16 No. 4, hlm. 379–388, **2022** (31 Okt 2022)
- **DOI:** 10.22146/ijccs.73910
- **Metode:** MFCC (YouTube) → CNN; 7 provinsi: Riau, Papua, DKI Jakarta, DIY, Sumatera Utara, Jawa Barat, Sulawesi Selatan
- **Hasil:** **74,03%**
- **Link:** https://journal.ugm.ac.id/ijccs/article/view/73910

### 2. LSTM-Based Classification of Indonesian Regional Song Lyrics by Language
- **Penulis:** Muhammad Rizky Anandita Priatama, Aviv Yuniar Rahman, Syahroni Wahyu Iriananda
- **Jurnal:** Buana Information Technology and Computer Sciences (BIT and CS), Vol. 7 No. 2, **2026** (29 Juli 2026), hlm. 1–11
- **DOI:** 10.36805/jh41mx81
- **Metode:** LSTM untuk klasifikasi teks lirik lagu daerah; 2.500 segmen, 5 bahasa (Jawa, Sunda, Batak, Minangkabau, Banjar); 5-fold CV — *bukan audio, pendekatan pelengkap*
- **Hasil:** **95,24%** (F1 95,26%)
- **Link:** https://journal.ubpkarawang.ac.id/bit-cs/article/download/12410/9385/35265

### 3. Regional Classification of Indonesian Folk Songs Based on K-NN and PCC-LDA Model *(pembanding non-deep-learning)*
- **Penulis:** Ferdinand Mahardhika, Harco Leslie Hendric Spits Warnars, Anto Satriyo Nugroho, Widodo Budiharto
- **Prosiding:** ICCoSITE 2023, IEEE, hlm. 708–713, **2023**
- **DOI:** 10.1109/ICCOSITE57641.2023.10127794
- **Metode:** Fitur MIR + PCC-LDA → K-NN (bukan DL); 500 lagu daerah, 10 provinsi (dataset IRSD)
- **Hasil:** **84,7%**
- **Link:** https://ieeexplore.ieee.org/document/10127794/

### 4. Klasifikasi Lagu Daerah di Indonesia dengan Metode Machine Learning *(pembanding non-deep-learning)*
- **Penulis:** Gst Ayu Vida Mastrika Giri, Made Leo Radhitya (Universitas Udayana)
- **Jurnal:** Jurnal Nasional Teknologi Informasi dan Aplikasinya (JNATIA), Vol. 1 No. 3, **2023**
- **DOI:** 10.24843/jnatia.2023.v01.i03.p29
- **Metode:** 67 fitur musik (MFCC, energy, spectral centroid), 500 lagu daerah 10 provinsi (IRSD) → SVM & K-NN
- **Hasil:** SVM RBF **73%**, K-NN **69%**
- **Link:** https://ejournal2.unud.ac.id/index.php/jnatia/article/view/1713

## B. Genre musik Indonesia

### 5. Classification of Indonesian Music Genres Using Transfer Learning with ResNet-50 and MFCC Feature Extraction
- **Penulis:** Yudha Alif Auliya, Dwiretno Istiyadi Swasono, Perdana Putro Harwanto
- **Jurnal:** Mathematical Modelling of Engineering Problems (IIETA), Vol. 12 No. 3, hlm. 840–850, **2025**
- **DOI:** 10.18280/mmep.120310
- **Metode:** ResNet-50 vs VGG-16 + MFCC; pop, dangdut, keroncong, campursari; split 80:20
- **Hasil:** ResNet-50 **99%** (F1 98%)
- **Link:** https://iieta.org/journals/mmep/paper/10.18280/mmep.120310

### 6. Detection of Indonesian Dangdut Music Genre with Foreign Music Genres Through Features Classification Using Deep Learning
- **Penulis:** Ferry Wahyu Wibowo, Wihayati
- **Prosiding:** ISMODE 2021, IEEE, hlm. 313–318, **2022** (29 Jan 2022)
- **DOI:** 10.1109/ISMODE53584.2022.9743085
- **Metode:** Deep learning; 100 lagu dangdut + GTZAN (1.000 lagu, 10 genre barat)
- **Hasil:** Kelas dangdut **88,89%**; akurasi keseluruhan ±76% setelah dangdut ditambahkan
- **Link:** https://ieeexplore.ieee.org/document/9743085/

### 7. Implementasi SuperTML Untuk Klasifikasi Genre Musik Indonesia
- **Penulis:** Joni Bastian, Made Hanindia Prami Swari, Andreas Nugroho Sihananto
- **Jurnal:** Harmoni: Jurnal Ilmu Komunikasi dan Sosial, Vol. 1 No. 4, hlm. 56–64, **2023**
- **DOI:** 10.59581/harmoni-widyakarya.v1i4.1516
- **Metode:** SuperTML (tabular → gambar) → pre-trained CNN DenseNet; pop, folk, rock, indie, dangdut
- **Hasil:** **67%**
- **Link:** https://doi.org/10.59581/harmoni-widyakarya.v1i4.1516

## C. Gamelan & alat musik tradisional (audio)

### 8. Deep learning for audio signal-based tempo classification scenarios
- **Penulis:** Muljono, Pulung Nurtantio Andono, Sari Ayu Wulandari, Harun Al Azies, Muhammad Naufal
- **Jurnal:** IAES International Journal of Artificial Intelligence, Vol. 13 No. 2, hlm. 1687–1701, **2024**
- **DOI:** 10.11591/ijai.v13.i2.pp1687-1701
- **Metode:** Tempo kendang gamelan (lambat/sedang/cepat); MFCC+CNN vs mel-spectrogram+CNN
- **Hasil:** MFCC+CNN terbaik **97%**
- **Link:** https://doi.org/10.11591/ijai.v13.i2.pp1687-1701

### 9. PENGEMBANGAN MODEL CONVLSTM UNTUK KLASIFIKASI AUDIO GAMELAN BALI
- **Penulis:** I Gede Risva Darma Sentana
- **Jurnal:** Jurnal Informatika dan Teknik Elektro Terapan (JITET), Vol. 14 No. 2, **2026** (13 Apr 2026)
- **DOI:** 10.23960/jitet.v14i2.9315
- **Metode:** ConvLSTM + MFCC/Chroma/Spectral Contrast; Angklung, Baleganjur, Gong Gede, Gong Kebyar, Semar Pegulingan; audio 10 detik
- **Hasil:** Validasi **75%** (Baleganjur F1 0,91; Gong Kebyar F1 0,50)
- **Link:** https://doi.org/10.23960/jitet.v14i2.9315

### 10. Sound detection of gamelan musical instruments using teachable machine
- **Penulis:** Yessi Yunitasari, Moch Yusuf Asyhari, Inung Diah Kurniawati, Latjuba Sofyana STT
- **Jurnal:** Journal of Soft Computing Exploration, Vol. 6 No. 2, hlm. 89–98, **2025**
- **DOI:** 10.52465/joscex.v6i2.576
- **Metode:** CNN (Teachable Machine), 9 alat gamelan: gong, kenong, saron, bonang, gambang, kendang, suling, siter, rebab
- **Hasil:** Test accuracy **83%** (train 99–100%)
- **Link:** https://doi.org/10.52465/joscex.v6i2.576

### 11. DEEP LEARNING-BASED CLASSIFICATION OF INDONESIAN TRADITIONAL MUSICAL INSTRUMENTS USING ACOUSTIC FEATURES
- **Penulis:** Warnia Nengsih, Audrey Huong Kah Ching, Zulkarnain, Devina Faustine
- **Jurnal:** NED University Journal of Research, Vol. 23 (Special Issue Icon3E'25), **2026** (23 Agu 2026)
- **DOI:** 10.35453/nedjr-icon3e2025-011-r1
- **Metode:** MFCC + augmentasi → CNN ringan; Angklung, Gamelan, Sape, Seruling (2.000 rekaman); vs SVM/Random Forest/K-NN
- **Hasil:** **85,71%** (F1 0,85)
- **Link:** https://doi.org/10.35453/nedjr-icon3e2025-011-r1

### 12. Generator of Javanese Gamelan Musical Note Using 1D CNN Multi-Label Classification
- **Penulis:** Arik Kurniawati, Yoyon Kusnendar Suprapto, Eko Mulyanto Yuniarno
- **Prosiding:** ICAMIMIA 2023, IEEE, hlm. 1–6, **2023** (14 Nov 2023)
- **DOI:** 10.1109/ICAMIMIA60881.2023.10427579
- **Metode:** 1D CNN multi-label untuk mengenali/membangkitkan notasi gamelan Jawa — *klasifikasi nada, bukan daerah asal*
- **Link:** https://doi.org/10.1109/ICAMIMIA60881.2023.10427579

### 13. Notation of Javanese Gamelan dataset for traditional music applications
- **Penulis:** Arik Kurniawati, Eko Mulyanto Yuniarno, Yoyon Kusnendar Suprapto, Noor Ifada, Nur Ikhsan Soewidiatmaka
- **Jurnal:** Data in Brief, Vol. 53, 110116, **2024**
- **DOI:** 10.1016/j.dib.2024.110116
- **Keterangan:** Artikel dataset notasi gamelan Jawa untuk penelitian deep learning (klasifikasi/pengenalan lagu gamelan per instrumen) — *berguna sebagai sumber data, bukan eksperimen klasifikasi daerah*
- **Link:** https://doi.org/10.1016/j.dib.2024.110116

## D. Emosi & citra alat musik (topik berdekatan, masih ≤ 5 tahun)

### 14. Multimodal music emotion recognition in Indonesian songs based on CNN-LSTM, XLNet transformers
- **Penulis:** Andrew Steven Sams, Amalia Zahra (BINUS)
- **Jurnal:** Bulletin of Electrical Engineering and Informatics, Vol. 12 No. 1, hlm. 355–364, **2023**
- **DOI:** 10.11591/eei.v12i1.4231
- **Metode:** Audio mel-spectrogram → CNN-LSTM + lirik XLNet → stacking + ANN
- **Hasil:** **80,56%**
- **Link:** https://doi.org/10.11591/eei.v12i1.4231

### 15. KLASIFIKASI CITRA ALAT MUSIK TRADISIONAL PULAU JAWA BERBASIS DEEP LEARNING MENGGUNAKAN ARSITEKTUR CNN
- **Penulis:** Sultan Muhamad Taufik Mamur, Mochammad Imam Sulistyo Sarjowo, Minarto
- **Jurnal:** Integrative Perspectives of Social and Science Journal (IPSSJ), Vol. 2 No. 03, hlm. 5307–5317, **2025** (19 Jul 2025)
- **Metode:** MobileNetV2 klasifikasi citra (bukan audio) + CRISP-DM, aplikasi mobile
- **Hasil:** Validasi **99,82%**, train 99,30%
- **Link:** https://ipssj.com/index.php/ojs/article/view/681

### 16. IMAGE CLASSIFICATION RECOGNITION OF GAMELAN MUSICAL INSTRUMENT TYPES USING CNN METHOD ANDROID BASED
- **Penulis:** Muhamad Mufid Bachri, Erna Dwi Astuti, Hidayatus Sibyan
- **Jurnal:** Clean Energy and Smart Technology, Vol. 2 No. 2, hlm. 56–70, **2024**
- **DOI:** 10.58641/cest.v2i2.81
- **Metode:** MobileNetV2 (TensorFlow Lite) klasifikasi citra alat gamelan, Android
- **Hasil:** Uji model **98%**, uji aplikasi 79%
- **Link:** https://journal.nacreva.com/index.php/cest/article/view/81

### 17. CLASSIFICATION OF HUMAN AND AI-GENERATED INDONESIAN POP SONGS BASED ON SPECTROGRAM USING CNN
- **Penulis:** Faris Nur Tsani, Wahyu Syaifullah Jauharis Saputra, Alfan Rizaldy Pratama
- **Jurnal:** Jurnal INSTEK, Vol. 11 No. 1, hlm. 91–104, **2026** (27 Apr 2026)
- **DOI:** 10.24252/instek.v11i1.65432
- **Metode:** ResNet-18 + spektrogram STFT; lagu pop Indonesia human vs AI (Suno/Udio) — *bukan musik daerah*
- **Hasil:** Test **93,01%**
- **Link:** https://doi.org/10.24252/instek.v11i1.65432

## E. Pendukung metodologi generik (GTZAN, hanya bila perlu referensi spektrogram)

### 18. Music Genre Classification Based on Spectrogram Using CNN-MobileNet
- **Penulis:** Donatus Leo, Alva Hendi Muhammad
- **Jurnal:** Sebatik, Vol. 29 No. 2, hlm. 467–475, **2025** (26 Des 2025)
- **DOI:** 10.46984/sebatik.v29i2.2634
- **Metode:** Spektrogram + augmentasi → CNN-MobileNet, GTZAN 6 genre barat
- **Hasil:** **83%**
- **Link:** https://doi.org/10.46984/sebatik.v29i2.2634

### 19. Deep Learning Approach for Music Genre Classification using Multi-Feature Audio Representations
- **Penulis:** Nurul Asanah, Irfan Pratama
- **Jurnal:** SISTEMASI, Vol. 14 No. 5, hlm. 2045–2054, **2025** (1 Sep 2025)
- **DOI:** 10.32520/stmsi.v14i5.5369
- **Metode:** Mel-spectrogram + Chroma + Spectral Contrast → CNN, GTZAN 10 genre
- **Hasil:** **91%**
- **Link:** https://sistemasi.ftik.unisi.ac.id/index.php/stmsi/article/view/5369

### 20. Implementasi Web Klasifikasi Suasana Hati Berdasarkan Potongan Lagu dengan Memanfaatkan CNN
- **Penulis:** Roy Fasti, Donny Avianto
- **Jurnal:** Jurnal Indonesia: Manajemen Informatika dan Komunikasi (JIMIK), Vol. 5 No. 1, hlm. 881–892, **2024**
- **DOI:** 10.35870/jimik.v5i1.573
- **Metode:** CNN untuk klasifikasi mood dari potongan lagu (400 data, audio → citra), split 80:20 — *dataset generik, bukan musik daerah*
- **Link:** https://doi.org/10.35870/jimik.v5i1.573

---

## Yang dikeluarkan (> 5 tahun, dari daftar sebelumnya)

| Jurnal | Tahun | Alasan |
|---|---|---|
| Juwita & Endah — Classification of Indonesian Music Using CNN (ICICoS) | 2019 | > 5 tahun |
| Furqon dkk. — Indonesian Music Genre Classification … DRNN (ICICoS) | 2019 | > 5 tahun |
| Wairata dkk. — Pengklasifikasian Genre Musik Indonesia … CNN (Sebatik) | 2021 | 1 Jun 2021, > 5 tahun |
| Wijaya dkk. — Indonesian Music Emotion Recognition (ASTESJ) | 2021 | > 5 tahun |

## Catatan skripsi/prosiding repository (tidak masuk hitungan jurnal)

- **Razaan (2025)** — *Penerapan Algoritma CNN untuk Klasifikasi Alat Musik Tradisional di Blitar Raya*. Skripsi Universitas Islam Balitar (+ versi prosiding INOTEK). CNN citra, 6 alat (Balungan, Bonang, Gambang, Kendang, Rebab, Slentho), test **86,67%**. Repository: https://repository.unisbablitar.ac.id/id/eprint/1631/
- **UIN SGD (repository)** — *Implementasi CNN untuk klasifikasi Lagu Lokal Daerah di Indonesia berdasarkan Nada dan Tempo* (MFCC+CNN). Skripsi: https://digilib.uinsgd.ac.id/75189/

## Rekomendasi kutipan (≤ 5 tahun)

- **Inti daerah asal:** No. 1 (Luis & Rokhman 2022) + No. 3–4 sebagai pembanding IRSD.
- **Genre + transfer learning:** No. 5 (ResNet-50 99%), No. 6–7.
- **Gamelan audio:** No. 8–11.
- Tambahkan No. 2 bila membahas klasifikasi berbasis lirik/bahasa.
- No. 18–20 hanya sebagai referensi metodologi spektrogram (GTZAN), jangan dipakai sebagai bukti kinerja pada musik daerah Indonesia.
