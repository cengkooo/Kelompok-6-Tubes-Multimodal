# Milestone 4 (M4) - Kelompok 06 · Nala Rupa

**Mata kuliah:** IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027)  
**Dosen pengampu:** I Wayan Wiprayoga Wisesa  
**Anggota kelompok:**

| # | Nama | NIM | Peran |
| :---: | :--- | :--- | :--- |
| 1 | Devina Kartika | `123140036` | 1 · Data dan Etika Data |
| 2 | Andryano Shevchenko Limbong | `123140205` | 2 · Baseline dan Pipeline |
| 3 | Ripaldy Saputra Lumbantoruan | `123140179` | 3 · Eksperimen Penyejajaran/Fusi |
| 4 | Muhammad Rafiq Ridho | `123140197` | 4 · Evaluasi dan Uji Kasus Sulit |
| 5 | Memory Simanjuntak | `123140095` | 5 · Integrasi dan Koordinasi |

## Arsitektur berkas dan alur kerja M4

```mermaid
flowchart LR
    Data["../bundle-mahasiswa (train 2.072, val 275)\nbundle-test (galeri 416, kueri 181)"] --> Script["reproduksi_m4_kelompok_06.py"]
    Script --> Cache["cache_emb/ (13 berkas .npy)"]
    Cache --> Script
    Script --> Hasil["hasil_m4/ (6 berkas JSON & CSV)"]
    Script --> TestCSV["m4/hasil_test_kelompok_06.csv (1.810 prediksi)"]
    Hasil --> Docx["m4/protokol-m4-kelompok-06.docx"]
    Docx --> Pdf["m4/m4_protokol_kelompok_06.pdf"]
```

Susunan direktori ruang kerja:

```text
Tugas Besar/
├── .venv/
├── bundle-mahasiswa/                (train.csv, val.csv, images/)
└── M4/
    ├── bundle-test/                 (galeri-test.csv, kueri-test.csv, images/, ATTRIBUTION.md, README.txt)
    ├── cache_emb/                   (13 berkas vektor fitur .npy dan mask hard-negative)
    ├── hasil_m4/                    (6 berkas keluaran JSON dan CSV evaluasi/audit M4)
    ├── m4/                          (instruksi, templat, PDF protokol final, CSV prediksi test)
    ├── m3_perbaikan_kasus_sulit.ipynb
    ├── reproduksi_m4_kelompok_06.py
    ├── log_kontribusi_kelompok_06.csv
    ├── todolist.md
    └── README.md
```

## 1. Isi dan fungsi folder `cache_emb/`

Folder `cache_emb/` menyimpan representasi vektor berdimensi `512` bertipe `float32` yang seluruhnya sudah dinormalisasi L2 (kecuali `train_punya_hn.npy` yang berupa penanda biner 1D). Tujuannya agar pelatihan adapter dan evaluasi di CPU tidak mengulang proses ekstraksi citra dan teks dari awal. Total terdapat `13` berkas:

| Berkas | Dimensi & tipe | Ukuran (byte) | Asal model / cara pembentukan | Fungsi spesifik |
| :--- | :--- | :---: | :--- | :--- |
| `train_gambar.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32` atas `train.csv` (`images/`) | Target visual saat melatih `Adapter1Lapis`, inisialisasi *Ridge*, evaluasi CV internal, dan audit *near-duplicate* gambar. |
| `train_teks_id.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32-multilingual-v1` atas `caption_id` mentah `train.csv` | Evaluasi *baseline* `E0` pada eksperimen *split* internal, pembuat kluster kemiripan teks, dan pembanding audit teks `train` vs `val`. |
| `train_teks_en.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32` atas `caption_en` `train.csv` | Jangkar kedua pada *dual-anchor loss* (`0,55 * gambar + 0,45 * teks EN` untuk *Ridge* dan loss kontrastif + kosinus). |
| `train_teks_id_b1.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32-multilingual-v1` atas rata-rata 3 templat `TEMPLAT_B1` setelah `normalisasi_teks` | Masukan teks latih utama untuk model `b1+c1` dan eksperimen perbandingan `random` vs `grouped split`. |
| `train_sub_caption_id.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32-multilingual-v1` atas frasa inti sebelum koma pertama (`ambil_kalimat_inti`) | Augmentasi pada 25% sampel tiap *mini-batch* latih agar adapter tidak terlalu bergantung pada kalimat deskriptif panjang. |
| `train_teks_id_b1_hn.npy` | `(2072, 512)`, `float32` | `4.243.584` | `clip-ViT-B-32-multilingual-v1` atas *caption* pengecoh sintetis `TEMPLAT_B1` dari `m3_perbaikan_kasus_sulit.ipynb` | Masukan *hard negative* (negasi, warna, relasi aksi/spasial) saat menguji varian kandidat `b1+c2` pada seleksi internal `train.csv`. |
| `train_punya_hn.npy` | `(2072,)`, `float32` | `8.416` | Mask biner dari fungsi `buat_hard_negatif()` (`910` bernilai `1.0`, `1.162` bernilai `0.0`) | Menandai baris `train.csv` yang memiliki pasangan pengecoh sintetis valid agar *hard-negative loss* pada pengujian `b1+c2` hanya dihitung pada baris bermask `1.0`. |
| `val_gambar.npy` | `(275, 512)`, `float32` | `563.328` | `clip-ViT-B-32` atas `val.csv` (`images/`) | Galeri evaluasi validasi untuk mengukur R@1/5/10, mAP@10, InfoNCE, serta audit visual `val` terhadap `train`. |
| `val_teks_id.npy` | `(275, 512)`, `float32` | `563.328` | `clip-ViT-B-32-multilingual-v1` atas `caption_id` mentah `val.csv` | Evaluasi *baseline* `E0` arah ID pada `val_full` (`275`) dan `val_clean` (`264`), serta audit kesamaan kosinus teks dengan `train`. |
| `val_teks_en.npy` | `(275, 512)`, `float32` | `563.328` | `clip-ViT-B-32` atas `caption_en` `val.csv` | Tolok ukur kinerja bahasa Inggris untuk menghitung *language gap* (`R@1 EN - R@1 ID`). |
| `val_teks_id_b1.npy` | `(275, 512)`, `float32` | `563.328` | `clip-ViT-B-32-multilingual-v1` atas 3 templat `TEMPLAT_B1` `val.csv` setelah `normalisasi_teks` | Masukan inferensi `b1+c1` saat menghitung skor akhir pada `val.csv` (tidak dipakai untuk *tuning*). |
| `test_gambar.npy` | `(416, 512)`, `float32` | `852.096` | `clip-ViT-B-32` atas `bundle-test/galeri-test.csv` (`t0001.jpg` sampai `t0416.jpg`) | Vektor seluruh `416` gambar galeri privat sebagai target pencarian saat membangkitkan `hasil_test_kelompok_06.csv`. |
| `test_kueri_b1.npy` | `(181, 512)`, `float32` | `370.816` | `clip-ViT-B-32-multilingual-v1` atas 3 templat `TEMPLAT_B1` dari `bundle-test/kueri-test.csv` (`q001` sampai `q181`) | Masukan kueri teks Indonesia ke *ensemble* 5 *seed* `b1+c1` untuk menentukan top-10 gambar galeri uji. |

Catatan: `reproduksi_m4_kelompok_06.py` otomatis membangun ulang `11` berkas utama (`train_*` kecuali `_hn`, `val_*`, dan `test_*`) jika folder `cache_emb/` kosong. Dua berkas `train_teks_id_b1_hn.npy` dan `train_punya_hn.npy` berasal dari eksperimen pembanding `b1+c2` pada fase seleksi internal `train.csv`.

## 2. Isi dan fungsi folder `hasil_m4/`

Folder `hasil_m4/` menyimpan seluruh keluaran numerik dan audit terstruktur hasil eksekusi M4 sebagai bahan bukti kuantitatif di `m4_protokol_kelompok_06.pdf`. Total terdapat `6` berkas:

1. **`audit_leakage.json`** (`717` byte, `14` kunci)
   - **Fungsi:** Merekam hasil pemeriksaan kebocoran akhir antara `train.csv` (`2.072`) dan `val.csv` (`275`).
   - **Kunci dan isi:** `train_baris` (`2072`), `val_baris` (`275`), `overlap_file` (`0`), `overlap_md5` (`0`), `overlap_sha256` (`0`), `near_dup_dhash_le_8` (`2`), `near_dup_dhash_contoh` (pasangan `svl_140084501.jpg` vs `svl_142113176.jpg` jarak `8`, dan `svl_143496781.jpg` vs `svl_141004060.jpg` jarak `0`), `near_dup_visual_cos_ge_095` (`6`), `near_dup_visual_cos_ge_090` (`23`), `caption_id_identik_baris` (`11`), `caption_id_identik_unik` (`10`), `caption_id_near_difflib_ge_075` (`34`), `caption_id_non_exact_cos_ge_098` (`15`), `caption_id_non_exact_cos_ge_095` (`103`).

2. **`perbandingan_split.csv`** (`802` byte, `9` baris data, `10` kolom)
   - **Fungsi:** Menyimpan hasil eksperimen `5-fold` x `5-seed` (`42` sampai `46`) pada `train.csv` untuk membandingkan skema pembagian data sekaligus menyeleksi model final tanpa melihat `val.csv`.
   - **Skema kolom:** `skema, model, R@1_mean, R@1_std, R@5_mean, R@5_std, R@10_mean, R@10_std, mAP@10_mean, mAP@10_std`.
   - **Cakupan baris:** `random_5fold`, `grouped_sim_5fold` (kluster kemiripan visual dan teks), dan `grouped_cat_5fold` (pengelompokan berdasarkan `category`), masing-masing untuk model `baseline`, `b1+c1`, dan `b1+c2`.

3. **`evaluasi_val_m4.json`** (`7.511` byte, `7` kunci tingkat atas)
   - **Fungsi:** Menyimpan hasil evaluasi lengkap model terpilih `b1+c1` dibandingkan `baseline` pada `val.csv`.
   - **Struktur kunci:** `baseline_val_full`, `baseline_val_clean`, `b1c1_5seed_val_full` (`mean` dan `std`), `b1c1_5seed_val_clean` (`mean` dan `std`), `b1c1_ensemble_val_full`, `b1c1_ensemble_val_clean`, dan `bootstrap_95ci`.
   - **Isi metrik:** Keempat arah pencarian (`teks_ID->gambar`, `teks_EN->gambar`, `gambar->teks_ID`, `gambar->teks_EN`) beserta `R@1`, `R@5`, `R@10`, `mAP@10`, `InfoNCE`, `gap_t2i_poin`, `gap_i2t_poin`, interval kepercayaan 95% (`5.000` resampel *bootstrap*), dan `macro_avg_R1_kategori_b1c1_ens` (`0,4073`).

4. **`per_kategori_val.csv`** (`734` byte, `11` baris data, `8` kolom)
   - **Fungsi:** Mengukur kinerja per kategori budaya pada `val.csv` agar performa kelas jarang tidak tersamar oleh kategori dominan (`kuliner` `106` sampel `val` / `792` `train`).
   - **Skema kolom:** `category, n_val, R1_base, R1_b1c1_ens, R5_b1c1_ens, R1_EN, n_train, catatan`.
   - **Isi penting:** Lima kategori dengan `n_val < 15` (`pakaian/tekstil` `12`, `flora/fauna` `8`, `transportasi` `4`, `upacara/ritual` `2`, dan `alat musik` `0` di `val` / `4` di `train`) diberi catatan `"n_val < 15 (jangan disimpulkan tunggal)"`.

5. **`per_native_lang_val.csv`** (`167` byte, `2` baris data, `6` kolom)
   - **Fungsi:** Memisahkan metrik `R@1` berdasarkan bahasa sumber `native_lang` pada `val.csv`.
   - **Skema kolom:** `native_lang, n_val, R1_base, R1_b1c1_ens, R1_EN, catatan`.
   - **Isi baris:** `Indonesian (ind)` (`n_val = 272`, `R1_base = 0,1985`, `R1_b1c1_ens = 0,3088`, `R1_EN = 0,3824`) dan `Javanese (jav)` (`n_val = 3`, seluruhnya `0,0`, bertanda `"n_val < 15 (jangan disimpulkan tunggal)"`).

6. **`log_reproduksi_m4.json`** (`520` byte, `9` kunci)
   - **Fungsi:** Catatan eksekusi skrip beku untuk verifikasi reproduksibilitas dan waktu komputasi CPU.
   - **Kunci dan isi:** `kelompok`, `model_final`, `cpu` (`Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`), `waktu_latih_5seed_detik` (`36,68`), `waktu_total_detik` (`276,89`), `csv_test_path`, `csv_test_baris_prediksi` (`1810`), `r1_5seed_val_full` (`mean = 0,3047`, `std = 0,0101`), `r1_ens_val_full` (`0,3055`).

## 3. Isi dan fungsi folder `m4/`

Folder `m4/` memuat panduan dan templat asli dari dosen serta dua berkas luaran resmi yang dikumpulkan ke LMS. Total terdapat `8` berkas:

| Berkas | Ukuran (byte) | Jenis | Isi dan fungsi |
| :--- | :---: | :--- | :--- |
| `instruksi.typ` | `3.351` | Panduan sumber (Typst) | Instruksi resmi deliverable M4: syarat pengumpulan Pertemuan 14 bersama Klinik, 5 langkah pengerjaan, format CSV pengajuan, patokan kontribusi 5 peran, rubrik 4 kriteria (skor 0 sampai 3), dan perintah kompilasi Typst. |
| `instruksi.docx` | `295.824` | Panduan terender (Word) | Versi Word dari `instruksi.typ` yang sudah memuat tabel penuh patokan kontribusi 5 peran dan tabel rubrik penilaian M4. |
| `protokol-m4.typ` | `2.511` | Templat kosong (Typst) | Templat sumber protokol M4 ber-*placeholder* `⟦…⟧` yang mengimpor `../_shared/lib.typ` dan `../grup.typ` (dua berkas impor eksternal ini tidak disertakan dalam arsip `m4.zip`). |
| `protokol-m4.docx` | `295.086` | Templat kosong (Word) | Templat Word asli protokol M4 dengan 5 bagian dan seluruh tabel kosong serta *placeholder* `⟦…⟧` (dipertahankan bersih sebagai acuan awal). |
| `protokol-m4-kelompok-06.docx` | `297.032` | Sumber laporan terisi (Word) | Salinan `protokol-m4.docx` yang sudah diisi lengkap dengan identitas Kelompok `06 · Nala Rupa`, metrik eksekusi sendiri dari `hasil_m4/`, analisis `random` vs `grouped split`, temuan *leakage* akhir, dan status pengajuan *test*. |
| `m4_protokol_kelompok_06.pdf` | `318.290` | **Artefak kumpul LMS (PDF)** | Dokumen protokol M4 final (`4` halaman A4) hasil ekspor langsung Microsoft Word dari `protokol-m4-kelompok-06.docx`. |
| `hasil_test_kelompok_NN.csv` | `108` | Kerangka contoh CSV | Kerangka 3 baris dari dosen (`arah,query_id,rank,hasil_id` diikuti 2 baris contoh `teks_ID->gambar,<query_id>,1/2,<image_id>`). |
| `hasil_test_kelompok_06.csv` | `54.510` | **Artefak kumpul LMS (CSV)** | Berkas pengajuan final untuk `bundle-test`: `1.811` baris (`1` header + `181` *query* `q001` sampai `q181` x `10` *rank* `1` sampai `10`, semua `arah = teks_ID->gambar`, semua `hasil_id` valid dalam `t0001` sampai `t0416`). |

## 4. Isi dan fungsi `m3_perbaikan_kasus_sulit.ipynb`

Berkas `m3_perbaikan_kasus_sulit.ipynb` (`1.319.040` byte, `37` sel dari sel `0` sampai sel `36`) adalah notebook pengembangan dan diagnostik M3 yang meneliti kelemahan model terhadap kasus sulit serta menguji kandidat perbaikan `b1+c2` di CPU. Rincian strukturnya:

- **Sel `0` sampai `4` (Pengaturan, pembacaan data, dan muat model):** Mengonfigurasi `SEED = 42`, `SEEDS_M2 = [42..46]`, `TAU = 0.07`, membaca `train.csv` (`2.072`) dan `val.csv` (`275`), memuat encoder beku `clip-ViT-B-32` dan `clip-ViT-B-32-multilingual-v1`, serta mendefinisikan fungsi `dengan_cache()`.
- **Sel `5` sampai `10` (Pencarian gambar dan definisi 7 kasus sulit):** Menyediakan fungsi `cari()` dan mendefinisikan 7 pasangan uji diagnostik pada `val.csv` dengan verifikasi visual manual (`SUDAH_DICEK_MANUAL = True`): `K1` objek tunggal (`svl_147562505.jpg`), `K2` negasi (`svl_140083990.jpg`), `K3` atribut warna (`svl_141004325.jpg`), `K4` relasi aksi/spasial (`svl_144425148.jpg`), `K5` penanda budaya (`svl_144425460.jpg`), `K6` bahasa Jawa (`svl_140084031.jpg`), dan `K7` salah ketik / *typo* (`svl_140084661.jpg`).
- **Sel `11` sampai `16` (Pendaftaran 3 sistem pembanding):**
  - `baseline`: encoder mentah Multilingual-CLIP (ID) dan CLIP (EN).
  - `b1+c1`: normalisasi `normalisasi_m0` + `3` templat budaya `TEMPLAT_B1` + `Adapter1Lapis` (`5` *seed*), memperoleh `R@1 val = 0,3047 ± 0,0054` dalam `32,11` detik CPU.
  - `b1+c2`: membuat *hard negative* sintetis pada `910/2.072` (`43,9%`) baris `train.csv` (`PASANGAN_ATRIBUT_RELASI`: negasi `dengan`/`tanpa`, warna, relasi aksi/spasial), melatih `AdapterPerbaikan` (residual linear + bottleneck MLP `hidden=128` dengan *InfoNCE + hard-negative softplus loss*), dan menambahkan *fallback* adaptif (`0,85 * emb_raw + 0,15 * emb_c2`) jika terdeteksi kata `KAMUS_JAWA`. Pada `val.csv`, `b1+c2` mencatat `R@1 = 0,2880 ± 0,0065` dalam `55,00` detik CPU (`0,3055` untuk *ensemble*).
- **Sel `17` sampai `23` (Evaluasi probabilitas kasus sulit, uji sensitivitas `TAU`, dan analisis):** Menghitung kosinus, probabilitas *softmax* pada `TAU` (`0,01`, `0,05`, `0,07`, `0,10`), peringkat di `val`, grafik `kasus_sulit.png`, serta membedah keterbatasan representasi *dual-encoder* (*bag-of-concepts*) pada relasi/negasi (`K2`, `K4`) dan kosakata dialek di luar `train.csv` (`K6`).
- **Sel `24` sampai `36` (Audit etika, keterwakilan, *bootstrap*, atribusi, dan log):** Mengukur kesenjangan per `native_lang` (`8a`), sebaran `11` lokasi negara dan `11` kategori budaya (`8b`), *bootstrap* 95% CI dan pemeriksaan 11 *caption* `val` identik `train` (`8c`), menyusun pernyataan etika dan limitasi 1 halaman, serta menyimpan teks atribusi `CC BY-SA 4.0` dan `log_m3.json`.

**Keterkaitan dengan M4:** Meskipun `b1+c2` unggul pada kasus negasi sintetis `K2`, evaluasi silang internal M4 di `train.csv` (`hasil_m4/perbandingan_split.csv`) menunjukkan `b1+c1` lebih tinggi dan stabil di ketiga skema *split* (`0,2552` vs `0,2393` pada `random_5fold`; `0,2256` vs `0,2122` pada `grouped_sim_5fold`; `0,1676` vs `0,1524` pada `grouped_cat_5fold`), sehingga `b1+c1` ditetapkan sebagai model final M4.

## 5. Isi dan fungsi `reproduksi_m4_kelompok_06.py`

Berkas `reproduksi_m4_kelompok_06.py` (`28.809` byte) adalah skrip Python mandiri yang dibekukan untuk menghasilkan seluruh angka protokol M4 dan berkas pengajuan `m4/hasil_test_kelompok_06.csv` secara deterministik di CPU.

### Konstanta utama dan argumen baris perintah

- `SEEDS = [42, 43, 44, 45, 46]`, `SEED_UTAMA = 42`, `TAU_TRAIN = 0.07`, `TAU_EVAL = 0.10`, `K_MAP = 10`, `TOP_K_TEST = 10`.
- `KAMUS_JAWA`: kamus statis `13` kata bahasa Jawa ke bahasa Indonesia dari M2 (`iki`, `sing`, `teko`, `tekan`, `karo`, `ambek`, `lan`, `sego`, `lawuh`, `panganan`, `bentuke`, `bunder`, `sawijine`).
- `TEMPLAT_B1`: 3 templat kueri budaya (`"{q}"`, `"Gambar tersebut merupakan {q}, salah satu budaya khas Indonesia."`, `"Sebuah foto berisi {q} tradisional di Indonesia."`).
- Argumen CLI `--skip-split-cv`: melewati komputasi ulang CV *random* vs *grouped split* jika `hasil_m4/perbandingan_split.csv` sudah ada.

### Rincian kelas dan fungsi

| Komponen | Peran dalam alur M4 |
| :--- | :--- |
| `deteksi_direktori()` | Menemukan lokasi relatif `../bundle-mahasiswa` dan `./bundle-test` secara portabel tanpa *hardcode* path mesin lokal, lalu menyiapkan `cache_emb/`, `hasil_m4/`, dan `m4/`. |
| `normalisasi_teks()` & `ambil_kalimat_inti()` | Menerapkan pemetaan `KAMUS_JAWA` pada teks kueri dan mengekstrak frasa inti sebelum koma pertama untuk `sub_caption` latih. |
| `muat_encoder_cpu()` | Memuat `clip-ViT-B-32` dan `clip-ViT-B-32-multilingual-v1` pada CPU dalam mode `eval()` dengan seluruh gradien dibekukan (`requires_grad = False`), memprioritaskan cache lokal (`local_files_only=True`). |
| `encode_gambar_batch()` & `encode_teks_b1()` | Mengekstrak fitur gambar per 32 citra RGB serta menghitung rata-rata embedding 3 templat `TEMPLAT_B1` ternormalisasi L2. |
| `siapkan_cache()` | Memeriksa kelengkapan `11` berkas `.npy` di `cache_emb/`; mengekstrak otomatis berkas yang belum ada lalu mengembalikan kamus matriks siap pakai. |
| `Adapter1Lapis` & `hitung_awal_ridge()` | Mendefinisikan proyeksi linear residual `512 -> 512` (`262.144` parameter, `alpha = 0,5`) dengan inisialisasi solusi tertutup *Ridge* (`gamma = 120,0`) terhadap target `0,55 * gambar + 0,45 * teks EN`. |
| `latih_b1_c1()` | Melatih `Adapter1Lapis` selama `20` *epoch* (`AdamW`, `lr = 2e-3`, `weight_decay = 2e-2`) memakai `WeightedRandomSampler` berbobot `1 / sqrt(n_kategori)` dan *multi-positive dual-anchor loss* (`lam = 0,45`) berbasis kluster *caption*. |
| `hitung_metrik()` | Menghitung `R@1`, `R@5`, `R@10`, `mAP@10`, dan `InfoNCE` dengan pengurutan menurun stabil (`np.argsort(..., kind="stable")`). |
| `jalankan_audit_leakage()` | Mengaudit tumpang-tindih `file`, MD5, SHA-256, *dHash* (`<= 8`), embedding visual (`>= 0,95` dan `>= 0,90`), serta kesamaan teks identik, `difflib >= 0,75`, dan kosinus teks, lalu menyimpan `hasil_m4/audit_leakage.json`. |
| `jalankan_perbandingan_split()` | Membangun kluster kemiripan (*union-find* atas *caption* identik, `cos_img >= 0,88`, `cos_txt >= 0,95`) lalu menjalankan `random_5fold`, `grouped_sim_5fold`, dan `grouped_cat_5fold` untuk `baseline` dan `b1+c1` di atas `train.csv`, lalu menyimpan `hasil_m4/perbandingan_split.csv`. |
| `evaluasi_val_lengkap()` | Mengevaluasi `baseline`, `b1+c1` 5 *seed*, dan *ensemble* 5 *seed* pada `val_full` (`275`) dan `val_clean` (`264`) untuk 4 arah pencarian, menghitung *bootstrap* 95% CI (`5.000` resampel), dan mengekspor `evaluasi_val_m4.json`, `per_kategori_val.csv`, serta `per_native_lang_val.csv`. |
| `buat_dan_validasi_test_csv()` | Menghitung rata-rata prediksi 5 *seed* `b1+c1` atas `test_kueri_b1.npy`, mencocokkan terhadap `416` gambar `test_gambar.npy`, menulis top-10 ke `m4/hasil_test_kelompok_06.csv`, lalu menjalankan asersi ketat: header tepat, total `1.810` baris prediksi, tanpa `NaN`, semua `arah == "teks_ID->gambar"`, urutan `q001` sampai `q181` lengkap, `rank` `1` sampai `10` utuh, tanpa duplikat `hasil_id` per kueri, dan seluruh `hasil_id` valid dalam `galeri-test.csv`. |
| `main()` | Mengorkestrasi seluruh tahapan secara berurutan dan menyimpan ringkasan waktu serta metrik ke `hasil_m4/log_reproduksi_m4.json`. |

## Prasyarat lingkungan dan cara menjalankan ulang

Dependensi Python (`../.venv`): `torch` (`2.15.0+cpu`), `sentence-transformers` (`6.3.0`), `numpy`, `pandas`, `scikit-learn`, dan `pillow`.

Menjalankan alur lengkap dari awal (termasuk CV `random` vs `grouped split`):

```powershell
& "..\.venv\Scripts\python.exe" reproduksi_m4_kelompok_06.py
```

Menjalankan audit, pelatihan final 5 *seed*, evaluasi `val`, serta pembuatan dan validasi `m4/hasil_test_kelompok_06.csv` dengan melewati CV *split* yang sudah tersimpan:

```powershell
& "..\.venv\Scripts\python.exe" reproduksi_m4_kelompok_06.py --skip-split-cv
```

## Ringkasan capaian dan waktu eksekusi nyata

- **Perangkat keras uji:** `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel` (`CPU-only`, `4` thread).
- **Durasi (`--skip-split-cv`):** ekstraksi cache `bundle-test` `79,77` detik; pelatihan `5` *seed* `36,68` detik; total eksekusi `276,89` detik.
- **Kinerja `val_full` (`N = 275`):** `baseline` ID->G `R@1 = 0,1964` (`95% CI: 0,1491-0,2436`, *language gap* `18,18` poin); `b1+c1` rata-rata `5` *seed* = `0,3047 ± 0,0101` (`R@5 = 0,6051`, `R@10 = 0,7215`, `mAP@10 = 0,4323`); `b1+c1` *ensemble* = `0,3055` (`95% CI: 0,2509-0,3600`, *language gap* `7,27` poin). Pada `val_clean` (`N = 264`), `b1+c1` rata-rata `5` *seed* = `0,2992 ± 0,0126`.
- **Perbandingan *split* pada `train.csv` (`b1+c1`):** `random_5fold` `0,2552 ± 0,0032` vs `grouped_sim_5fold` `0,2256 ± 0,0023` (`-2,96` poin) dan `grouped_cat_5fold` `0,1676 ± 0,0020` (`-8,76` poin).

## Atribusi data dan model

- **Dataset:** SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`, diturunkan dari `SEACrowd/sea-vl_crowdsourcing`), lisensi **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** (`https://creativecommons.org/licenses/by-sa/4.0/`).
- **Sitasi wajib:** Cahyawijaya, S., et al. (2025). *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia.* ACL 2025.
- **Model *encoder* beku:** `sentence-transformers/clip-ViT-B-32` (Radford et al., ICML 2021) dan `sentence-transformers/clip-ViT-B-32-multilingual-v1` (Reimers & Gurevych, EMNLP 2020).
