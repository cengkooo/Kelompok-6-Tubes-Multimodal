# Proyek Akhir Multimodal: Kelompok 06 (Nala Rupa)

Cross-modal retrieval pada data budaya Indonesia (SEA-VL Indonesian subset).  
Mata kuliah **IF25-40304 Pembelajaran Mesin Multimodal**, Program Studi Teknik Informatika, Institut Teknologi Sumatera (ITERA), Semester Ganjil 2026/2027.  
**Dosen pengampu:** I Wayan Wiprayoga Wisesa (`wayan.wisesa@if.itera.ac.id`)

---

## Anggota dan peran

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Devina Kartika | `123140036` | 1. Data dan Etika Data |
| Andryano Shevchenko Limbong | `123140205` | 2. Baseline dan Pipeline |
| Ripaldy Saputra Lumbantoruan | `123140179` | 3. Eksperimen Penyejajaran/Fusi |
| Muhammad Rafiq Ridho | `123140197` | 4. Evaluasi dan Uji Kasus Sulit |
| Memory Simanjuntak | `123140095` | 5. Integrasi dan Koordinasi |

---

## Persiapan

Membutuhkan **Python 3.10 atau lebih baru**. Tidak membutuhkan GPU (seluruh ekstraksi fitur, pelatihan adapter, evaluasi, dan inferensi berjalan penuh di **CPU**).

### 1. Membuat lingkungan virtual dan memasang dependensi

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas torch transformers sentence-transformers pillow scikit-learn matplotlib jupyter
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas torch transformers sentence-transformers pillow scikit-learn matplotlib jupyter
```

### 2. Menyiapkan bundel data dari LMS

Letakkan bundel data dari LMS (`images/`, `train.csv`, `val.csv`, `ATTRIBUTION.md`) pada folder `bundle-mahasiswa/` di root repositori ini (atau satu tingkat di atasnya: `../bundle-mahasiswa/`).  
Untuk menjalankan tahap inferensi *test* satu kali (M4 / model final), letakkan bundel uji privat (`galeri-test.csv`, `kueri-test.csv`, `images/`) pada folder `bundle-test/` (atau `../bundle-test/`). Bila `bundle-test/` tidak tersedia, `run_all.py` otomatis melewati tahap inferensi *test* dan tetap menjalankan pelatihan serta verifikasi model final pada `train.csv` dan `val.csv`.

```text
Kelompok-6-Tubes-Multimodal/
├── bundle-mahasiswa/                # Tidak di-commit ke repo (unduh dari LMS)
│   ├── images/
│   ├── train.csv                    # 2.072 pasangan gambar-teks
│   ├── val.csv                      # 275 pasangan gambar-teks
│   └── ATTRIBUTION.md
├── bundle-test/                     # Opsional, tidak di-commit (unduh dari LMS)
│   ├── images/
│   ├── galeri-test.csv              # 416 gambar galeri
│   └── kueri-test.csv               # 181 kueri teks ID
├── run_all.py                       # Skrip model final (B1+C1) & inferensi test di CPU
├── m1_kelompok06.ipynb              # Notebook M1: baseline 4 arah & audit kualitas data
├── m2__kelompok06.ipynb             # Notebook M2: penyejajaran/fusi (B1+C1) & ablation study
├── m3_kasus_sulit.ipynb             # Notebook M3: uji kasus sulit & analisis etika
├── m4_protokol_dan_test.ipynb       # Notebook M4: protokol evaluasi, grouped split, & test
├── hasil_final/                     # Dibuat otomatis saat run_all.py dijalankan
├── cache_emb/                       # Dibuat otomatis untuk cache vektor embedding CLIP
└── README.md
```

> **Catatan:** *Test set* tidak disertakan di repositori ini dan tidak pernah dipakai untuk pelatihan maupun penyetelan (*tuning*). Metrik evaluasi (`Recall@K`, `mAP@10`, `InfoNCE`) hanya dihitung pada `val.csv` serta validasi silang `train.csv`.

---

## Menjalankan ulang

### Penetapan *seed*

*Seed* ditetapkan secara eksplisit pada [`run_all.py`](run_all.py) (argumen `--seed`, default `42`) dan sel konfigurasi awal setiap notebook (`m1`–`m4`):
- `SEED_UTAMA = 42` (`random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.Generator().manual_seed`, `torch.set_num_threads(4)`)
- `SEEDS = [42, 43, 44, 45, 46]` (5 *seed* untuk pelatihan `Adapter1Lapis` dan *ensemble* final `b1+c1`)
- `TAU_TRAIN = 0.07`, `TAU_EVAL = 0.10`, `K_MAP = 10`, `TOP_K_TEST = 10`

### Cara 1 — Menjalankan model final & inferensi *test* (`run_all.py`)

Skrip [`run_all.py`](run_all.py) difokuskan khusus untuk **model final `B1+C1`** (normalisasi kata Jawa + 3 templat budaya + `Adapter1Lapis` 5 *seed*): melatih model final pada `train.csv`, memverifikasi metrik pada `val.csv` (`val_full` & `val_clean`), serta menjalankan inferensi satu kali pada `bundle-test/` untuk menghasilkan dan memvalidasi `hasil_final/hasil_test_kelompok_06.csv`:

```bash
# Jalankan model final B1+C1 dan hasilkan prediksi test (CPU-only)
python run_all.py --seed 42
```

Opsi tambahan:
```bash
# Menentukan jalur folder data, test, cache, dan keluaran secara manual
python run_all.py --seed 42 --data-dir ./bundle-mahasiswa --test-dir ./bundle-test --out-dir ./hasil_final
```

### Cara 2 — Reproduksi lengkap per tahap milestone (M1–M4) melalui notebook

```bash
# 1. Baseline (M1)
jupyter nbconvert --to notebook --execute --inplace m1_kelompok06.ipynb

# 2. Varian penyejajaran/fusi dan ablation (M2)
jupyter nbconvert --to notebook --execute --inplace m2__kelompok06.ipynb

# 3. Uji kasus sulit dan etika (M3)
jupyter nbconvert --to notebook --execute --inplace m3_kasus_sulit.ipynb

# 4. Protokol evaluasi dan prediksi test (M4)
jupyter nbconvert --to notebook --execute --inplace m4_protokol_dan_test.ipynb
```

### Perangkat uji dan waktu eksekusi

- **Perangkat uji:** CPU Intel (`Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`, 4 thread) / **16 GB RAM**, tanpa GPU.
- **Waktu jalan dari cache kosong (`run_all.py`):** ~8–12 menit (ekstraksi awal embedding CLIP gambar + teks di CPU tersimpan otomatis ke `cache_emb/`).
- **Waktu jalan dengan `cache_emb/` tersedia (`run_all.py`):** ~30–45 detik total (melatih model final `b1+c1` 5 *seed*, verifikasi `val.csv`, serta membangkitkan & memvalidasi `hasil_test_kelompok_06.csv`).

---

## Berkas

### Berkas di repositori

| Berkas | Isi |
| :--- | :--- |
| `README.md` | Dokumentasi proyek akhir, anggota dan peran, persiapan lingkungan, perintah reproduksi, dan atribusi lisensi. |
| `run_all.py` | Skrip Python deterministik khusus **model final `B1+C1`** (5 *seed* `Adapter1Lapis`) untuk pelatihan di CPU, verifikasi `val.csv`, dan inferensi + validasi `hasil_test_kelompok_06.csv`. |
| `m1_kelompok06.ipynb` | Notebook Milestone 1: audit kualitas data, ekstraksi embedding CLIP beku, dan evaluasi baseline 4 arah. |
| `m2__kelompok06.ipynb` | Notebook Milestone 2: normalisasi istilah daerah, *prompt ensemble* (`b1`/`b2`), adapter ringan (`c1`/`c2`), *ablation study*, dan biaya CPU. |
| `m3_kasus_sulit.ipynb` | Notebook Milestone 3: pengujian kasus sulit (`K1`–`K7`), analisis keterbatasan *dual-encoder*, dan evaluasi etika. |
| `m4_protokol_dan_test.ipynb` | Notebook Milestone 4: audit *leakage* akhir, perbandingan `random` vs `grouped split`, evaluasi `val_full`/`val_clean`, *bootstrap* 95% CI, dan inferensi *test set*. |

### Berkas keluaran yang dihasilkan

Angka mentah dan keluaran eksekusi dihasilkan otomatis ke folder `hasil_final/` (dari `run_all.py`) dan folder keluaran masing-masing notebook (`hasil_m1/`, `hasil_m2_optimasi/`, `hasil_m3_kasus_sulit/`, `hasil_m4/`):

| Berkas keluaran `run_all.py` (`hasil_final/`) | Isi |
| :--- | :--- |
| `hasil_test_kelompok_06.csv` | Prediksi top-10 untuk 181 kueri *test* (`1.810` baris prediksi + 1 header, arah `teks_ID->gambar`, tervalidasi 8 asersi ketat). |
| `log_reproduksi_final.json` | Log perangkat uji, *seed*, waktu eksekusi, jumlah parameter dilatih, serta ringkasan metrik `val_full` & `val_clean`. |
| `ATRIBUSI_CC_BY_SA_4.0.txt` | Teks atribusi resmi dataset SEA-VL dan encoder beku CLIP. |

---

## Ringkasan hasil utama (`val.csv` dan `train.csv`)

Seluruh angka evaluasi berasal dari eksekusi nyata pada `val.csv` dan validasi silang pada `train.csv` (tanpa menghitung metrik *test set* privat):

- **Baseline M1 (`val_full`, N = 275):** `ID->G R@1 = 0,1964` (`R@5 = 0,4182`, `R@10 = 0,5055`, `mAP@10 = 0,2830`), *language gap* `18,55` poin terhadap `EN->G` (`R@1 = 0,3818`).
- **Ablation M2 (`val_full`, 5 *seed*):** `Baseline = 0,1964` → `Hanya B1 = 0,1927` (`-0,36` poin) → `Hanya C1 = 0,2953 ± 0,0135` (`+9,89` poin) → `B1+C1 Final = 0,3047 ± 0,0054` (`+10,84` poin, `mAP@10 = 0,4326`).
- **Model Final `B1+C1` Ensemble (`val_full`):** `ID->G R@1 = 0,3091` (`R@5 = 0,6145`, `R@10 = 0,7273`, `mAP@10 = 0,4379`, 95% CI: `0,2545–0,3636`), memangkas *language gap* dari `18,55` poin menjadi `7,27` poin. Pada `val_clean` (`N = 264`), rata-rata 5 *seed* = `0,2992 ± 0,0076` (*ensemble* = `0,3030`).
- **Perbandingan *split* pada `train.csv` (`b1+c1`, 5-fold × 5-seed):** `random_5fold` `0,2525 ± 0,0029` vs `grouped_sim_5fold` `0,2299 ± 0,0036` (`-2,26` poin) dan `grouped_cat_5fold` `0,1645 ± 0,0030` (`-8,80` poin).

---

## Atribusi

- **Data:** SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`, diturunkan dari `SEACrowd/sea-vl_crowdsourcing`), lisensi **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** — https://creativecommons.org/licenses/by-sa/4.0/.
- **Sitasi dataset:** Cahyawijaya, S., et al. (2025). *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
- **Model *encoder* beku:** `sentence-transformers/clip-ViT-B-32` (Radford et al., ICML 2021) dan `sentence-transformers/clip-ViT-B-32-multilingual-v1` (Reimers & Gurevych, EMNLP 2020; Carlsson et al., 2022).
