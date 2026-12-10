#!/usr/bin/env python3
"""
================================================================================
PROYEK AKHIR MULTIMODAL — KELOMPOK 06 (NALA RUPA)
Skrip Model Final (B1+C1) & Inferensi Test Privat — CPU-Only & Deterministik
================================================================================
Mata kuliah  : IF25-40304 Pembelajaran Mesin Multimodal (Ganjil 2026/2027)
Institusi    : Program Studi Teknik Informatika, Institut Teknologi Sumatera
Dosen        : I Wayan Wiprayoga Wisesa (wayan.wisesa@if.itera.ac.id)

Anggota Kelompok 06 (Nala Rupa):
  1. Devina Kartika                 (123140036) - Data dan Etika Data
  2. Andryano Shevchenko Limbong    (123140205) - Baseline dan Pipeline
  3. Ripaldy Saputra Lumbantoruan   (123140179) - Eksperimen Penyejajaran/Fusi
  4. Muhammad Rafiq Ridho           (123140197) - Evaluasi dan Uji Kasus Sulit
  5. Memory Simanjuntak             (123140095) - Integrasi dan Koordinasi

Ringkasan Model Final (b1+c1):
  - Encoder beku : clip-ViT-B-32 (gambar & anchor teks EN) dan
                   clip-ViT-B-32-multilingual-v1 (teks ID)
  - Komponen B1  : Normalisasi kata Jawa (murni dari train.csv) + Prompt Ensemble
                   3 templat budaya Indonesia (L2-normalized)
  - Komponen C1  : Adapter1Lapis (proyeksi linear residual 512x512, 262.144
                   parameter, warm-start Ridge, Multi-Positive Dual-Anchor Loss)
  - Ensemble     : Rata-rata proyeksi 5 seed [seed..seed+4] + L2-normalisasi

ATRIBUSI DATA & MODEL (CC BY-SA 4.0):
  - Dataset : SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id,
              diturunkan dari SEACrowd/sea-vl_crowdsourcing).
  - Lisensi : Creative Commons Attribution-ShareAlike 4.0 International
              (https://creativecommons.org/licenses/by-sa/4.0/).
  - Sitasi  : Cahyawijaya, S., et al. (2025). Crowdsource, Crawl, or Generate?
              Creating SEA-VL, a Multicultural Vision-Language Dataset for
              Southeast Asia. ACL.
  - Encoder : sentence-transformers/clip-ViT-B-32 (Radford et al., ICML 2021) &
              sentence-transformers/clip-ViT-B-32-multilingual-v1
              (Reimers & Gurevych, EMNLP 2020; Carlsson et al., 2022).

Cara menjalankan (dari nol di CPU, tanpa GPU):
  python run_all.py --seed 42
  python run_all.py --seed 42 --data-dir ./bundle-mahasiswa --test-dir ./bundle-test
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


# ---------------------------------------------------------------------------
# Konstanta model final (seluruh kamus & templat berasal 100% dari train.csv)
# ---------------------------------------------------------------------------
MODEL_GAMBAR = [
    "sentence-transformers/clip-ViT-B-32",
    "sentence-transformers/clip-ViTB-32",
]
MODEL_TEKS_ID = [
    "sentence-transformers/clip-ViT-B-32-multilingual-v1",
    "sentence-transformers/clip-ViTB-32-multilingual-v1",
]

TAU_TRAIN = 0.07
TAU_EVAL = 0.10
K_MAP = 10
TOP_K_TEST = 10

KAMUS_JAWA = {
    "iki": "ini",
    "sing": "yang",
    "teko": "dari",
    "tekan": "dari",
    "karo": "dengan",
    "ambek": "dengan",
    "lan": "dan",
    "sego": "nasi",
    "lawuh": "lauk",
    "panganan": "makanan",
    "bentuke": "bentuknya",
    "bunder": "bulat",
    "sawijine": "satunya",
}

TEMPLAT_B1 = [
    "{q}",
    "Gambar tersebut merupakan {q}, salah satu budaya khas Indonesia.",
    "Sebuah foto berisi {q} tradisional di Indonesia.",
]

ATRIBUSI_TEKS = """================================================================================
ATRIBUSI DATA, MODEL, DAN LISENSI — KELOMPOK 06 (NALA RUPA)
================================================================================
Dataset : SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id,
          diturunkan dari SEACrowd/sea-vl_crowdsourcing).
Lisensi : Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
          https://creativecommons.org/licenses/by-sa/4.0/
Sitasi  : Cahyawijaya, S., et al. (2025). Crowdsource, Crawl, or Generate?
          Creating SEA-VL, a Multicultural Vision-Language Dataset for
          Southeast Asia. ACL.

Model encoder beku:
- sentence-transformers/clip-ViT-B-32 (Radford et al., ICML 2021)
- sentence-transformers/clip-ViT-B-32-multilingual-v1 (Reimers & Gurevych, 2020)
================================================================================
"""


# ---------------------------------------------------------------------------
# Utilitas umum, deteksi direktori, dan pra-pemrosesan teks (Komponen B1)
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def deteksi_direktori(
    data_dir_arg: Optional[str],
    test_dir_arg: Optional[str],
    cache_dir_arg: Optional[str],
    out_dir_arg: str,
) -> Tuple[str, Optional[str], str, str]:
    cwd = os.path.abspath(".")
    if data_dir_arg:
        data_dir = os.path.abspath(data_dir_arg)
    else:
        kandidat = [
            os.path.join(cwd, "bundle-mahasiswa"),
            os.path.join(cwd, "..", "bundle-mahasiswa"),
        ]
        data_dir = next(
            (os.path.abspath(p) for p in kandidat if os.path.exists(os.path.join(p, "train.csv"))),
            None,
        )
    if not data_dir or not os.path.exists(os.path.join(data_dir, "train.csv")):
        raise FileNotFoundError(
            "Folder bundle-mahasiswa (train.csv & val.csv) tidak ditemukan. "
            "Gunakan --data-dir atau letakkan di ./bundle-mahasiswa."
        )

    if test_dir_arg:
        test_dir = os.path.abspath(test_dir_arg)
        if not os.path.exists(os.path.join(test_dir, "galeri-test.csv")):
            test_dir = None
    else:
        kandidat_t = [
            os.path.join(cwd, "bundle-test"),
            os.path.join(cwd, "..", "bundle-test"),
        ]
        test_dir = next(
            (os.path.abspath(p) for p in kandidat_t if os.path.exists(os.path.join(p, "galeri-test.csv"))),
            None,
        )

    if cache_dir_arg:
        cache_dir = os.path.abspath(cache_dir_arg)
    else:
        kandidat_c = [
            os.path.join(cwd, "cache_emb"),
            os.path.join(cwd, "..", "cache_emb"),
        ]
        cache_dir = next(
            (os.path.abspath(p) for p in kandidat_c if os.path.exists(os.path.join(p, "train_gambar.npy"))),
            os.path.abspath(os.path.join(cwd, "cache_emb")),
        )

    out_dir = os.path.abspath(out_dir_arg)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    return data_dir, test_dir, cache_dir, out_dir


def normalisasi_teks(teks: str) -> str:
    kata_baru = []
    for kata in str(teks).strip().split():
        bersih = kata.lower().strip(",.")
        akhir = "," if kata.endswith(",") else ("." if kata.endswith(".") else "")
        if bersih in KAMUS_JAWA:
            ganti = KAMUS_JAWA[bersih]
            kata_baru.append((ganti.capitalize() if kata and kata[0].isupper() else ganti) + akhir)
        else:
            kata_baru.append(kata)
    return " ".join(kata_baru)


def ambil_kalimat_inti(teks: str, max_kata: int = 6) -> str:
    bagian = str(teks).split(",")[0].strip()
    for awalan in ["Gambar tersebut merupakan ", "Sebuah foto berisi ", "Foto ", "Ini "]:
        if bagian.lower().startswith(awalan.lower()):
            bagian = bagian[len(awalan) :]
    return " ".join(bagian.split()[:max_kata]).strip(" .,")


# ---------------------------------------------------------------------------
# Pemuatan encoder CLIP beku & ekstraksi embedding dengan cache
# ---------------------------------------------------------------------------
class EncoderLazy:
    """Memuat encoder CLIP beku di CPU hanya jika cache embedding belum tersedia."""

    def __init__(self) -> None:
        self._g = None
        self._t = None

    def _muat(self, daftar_nama: List[str]):
        from sentence_transformers import SentenceTransformer

        galat = []
        for nama in daftar_nama:
            for offline in (True, False):
                try:
                    mdl = SentenceTransformer(nama, device="cpu", local_files_only=offline)
                    mdl.eval()
                    for p in mdl.parameters():
                        p.requires_grad = False
                    return mdl
                except Exception as exc:
                    galat.append(f"{nama} (offline={offline}): {exc}")
        raise RuntimeError("Model tidak bisa dimuat:\n" + "\n".join(galat))

    @property
    def gambar(self):
        if self._g is None:
            self._g = self._muat(MODEL_GAMBAR)
        return self._g

    @property
    def teks_id(self):
        if self._t is None:
            self._t = self._muat(MODEL_TEKS_ID)
        return self._t


def encode_teks(model, daftar: List[str], batch: int = 64) -> np.ndarray:
    return model.encode(
        list(daftar),
        batch_size=batch,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def encode_teks_b1(model, daftar: List[str], batch: int = 64) -> np.ndarray:
    teks_norm = [normalisasi_teks(t) for t in daftar]
    embs = [encode_teks(model, [tpl.format(q=q) for q in teks_norm], batch=batch) for tpl in TEMPLAT_B1]
    rata = np.mean(embs, axis=0)
    return (rata / np.linalg.norm(rata, axis=1, keepdims=True)).astype(np.float32)


def encode_gambar(model, daftar_path: List[str], batch: int = 32) -> np.ndarray:
    hasil = []
    for i in range(0, len(daftar_path), batch):
        imgs = [Image.open(p).convert("RGB") for p in daftar_path[i : i + batch]]
        hasil.append(
            model.encode(
                imgs,
                batch_size=batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )
    return np.vstack(hasil).astype(np.float32)


def dengan_cache(cache_dir: str, nama_file: str, fungsi) -> np.ndarray:
    jalur = os.path.join(cache_dir, nama_file)
    if os.path.exists(jalur):
        return np.load(jalur).astype(np.float32)
    t0 = time.time()
    x = fungsi().astype(np.float32)
    np.save(jalur, x)
    print(f"  [cache baru] {nama_file} {x.shape} ({time.time() - t0:.2f} dtk)")
    return x


# ---------------------------------------------------------------------------
# Arsitektur Model Final: Adapter1Lapis (Komponen C1) & Pelatihan
# ---------------------------------------------------------------------------
class Adapter1Lapis(nn.Module):
    """Adapter proyeksi linear residual 1 lapis di atas embedding beku (262.144 parameter)."""

    def __init__(self, w_awal: np.ndarray, alpha: float = 0.5) -> None:
        super().__init__()
        self.linear = nn.Linear(512, 512, bias=False)
        self.alpha = alpha
        self.linear.weight.data.copy_(torch.from_numpy(w_awal))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (1.0 - self.alpha) * x + self.alpha * self.linear(x)
        return F.normalize(out, p=2, dim=-1)


def hitung_awal_ridge(x_np: np.ndarray, e_np: np.ndarray, ten_np: np.ndarray, gamma: float = 120.0) -> np.ndarray:
    y = 0.55 * e_np + 0.45 * ten_np
    y = y / np.linalg.norm(y, axis=1, keepdims=True)
    ident = np.eye(512, dtype=np.float64)
    x64 = x_np.astype(np.float64)
    return np.linalg.solve(
        x64.T @ x64 + gamma * ident,
        x64.T @ y.astype(np.float64) + gamma * ident,
    ).T.astype(np.float32)


def latih_adapter_c1(
    x_tr: np.ndarray,
    x_sub: np.ndarray,
    e_tr: np.ndarray,
    ten_tr: np.ndarray,
    kategori_series: pd.Series,
    caption_series: pd.Series,
    seed: int,
    epochs: int = 20,
    lr: float = 2e-3,
    lam: float = 0.45,
) -> Adapter1Lapis:
    set_seed(seed)
    kat_cnt = kategori_series.value_counts().to_dict()
    bobot = np.array([1.0 / np.sqrt(kat_cnt[k]) for k in kategori_series], dtype=np.float32)
    bobot = bobot / bobot.mean()
    grup, _ = pd.factorize(caption_series.astype(str).str.lower().str.strip())

    w0 = hitung_awal_ridge(x_tr, e_tr, ten_tr)
    ds = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(x_sub),
        torch.from_numpy(e_tr),
        torch.from_numpy(ten_tr),
        torch.from_numpy(grup),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=64,
        sampler=WeightedRandomSampler(bobot, len(bobot), replacement=True, generator=gen),
    )

    mdl = Adapter1Lapis(w0)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=2e-2)
    mdl.train()
    for _ in range(epochs):
        for xb, xsub, eb, enb, gb in loader:
            xb = torch.where(torch.rand(len(xb), 1) < 0.25, xsub, xb)
            tp = mdl(xb)
            tgt = (gb[:, None] == gb[None, :]).float()
            tgt = tgt / tgt.sum(1, keepdim=True)
            lg = (tp @ eb.T) / TAU_TRAIN
            len_ = (tp @ enb.T) / TAU_TRAIN
            loss_g = 0.5 * (
                -(tgt * F.log_softmax(lg, 1)).sum(1).mean()
                - (tgt * F.log_softmax(lg.T, 1)).sum(1).mean()
            )
            loss_en = 0.5 * (-(tgt * F.log_softmax(len_, 1)).sum(1).mean()) + 0.5 * (
                1.0 - (tp * enb).sum(-1)
            ).mean()
            loss = lam * loss_g + (1.0 - lam) * loss_en
            opt.zero_grad()
            loss.backward()
            opt.step()
    mdl.eval()
    return mdl


def proyeksi_ensemble(models: List[nn.Module], x_np: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    x_t = torch.from_numpy(x_np)
    with torch.no_grad():
        per_seed = [m(x_t).numpy() for m in models]
    ens = np.mean(per_seed, axis=0)
    ens = (ens / np.linalg.norm(ens, axis=1, keepdims=True)).astype(np.float32)
    return per_seed, ens


# ---------------------------------------------------------------------------
# Metrik evaluasi validasi (hanya pada val.csv, tidak pernah pada test set)
# ---------------------------------------------------------------------------
def hitung_metrik(sim: np.ndarray, k_map: int = K_MAP, tau: float = TAU_EVAL) -> Dict[str, float]:
    n = sim.shape[0]
    rank = np.argsort(-sim, axis=1, kind="stable")
    rel = np.eye(n, dtype=bool)
    rel_urut = np.take_along_axis(rel, rank, axis=1)
    hasil = {f"R@{k}": float(rel_urut[:, :k].any(axis=1).mean()) for k in (1, 5, 10)}
    hits = rel_urut[:, :k_map]
    prec = hits.cumsum(axis=1) / np.arange(1, k_map + 1)
    hasil[f"mAP@{k_map}"] = float((prec * hits).sum(axis=1).mean())
    z = (sim / tau) - (sim / tau).max(axis=1, keepdims=True)
    hasil["InfoNCE"] = float(-np.diag(z - np.log(np.exp(z).sum(axis=1, keepdims=True))).mean())
    return hasil


# ---------------------------------------------------------------------------
# Alur utama: Latih Model Final B1+C1 -> Verifikasi Val -> Inferensi Test
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pelatihan model final B1+C1 (5 seed) & inferensi test privat Kelompok 06 di CPU."
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed utama (default: 42; 5-seed = [seed..seed+4]).")
    parser.add_argument("--data-dir", type=str, default=None, help="Path folder bundle-mahasiswa.")
    parser.add_argument("--test-dir", type=str, default=None, help="Path folder bundle-test (opsional).")
    parser.add_argument("--cache-dir", type=str, default=None, help="Path folder cache_emb.")
    parser.add_argument("--out-dir", type=str, default="hasil_final", help="Path folder keluaran final.")
    args = parser.parse_args()

    t_start = time.time()
    torch.set_num_threads(4)
    seed_utama = args.seed
    seeds = [seed_utama + i for i in range(5)]
    set_seed(seed_utama)

    data_dir, test_dir, cache_dir, out_dir = deteksi_direktori(
        args.data_dir, args.test_dir, args.cache_dir, args.out_dir
    )
    print(f"=== Model Final B1+C1 Kelompok 06 (Nala Rupa) | SEED={seed_utama} ({seeds}) ===")
    print(f"DATA_DIR  : {data_dir}")
    print(f"TEST_DIR  : {test_dir or '(tidak ditemukan — inferensi test dilewati)'}")
    print(f"CACHE_DIR : {cache_dir}")
    print(f"OUT_DIR   : {out_dir}")

    df_train = pd.read_csv(os.path.join(data_dir, "train.csv")).dropna(subset=["file", "caption_id", "caption_en"]).reset_index(drop=True)
    df_val = pd.read_csv(os.path.join(data_dir, "val.csv")).dropna(subset=["file", "caption_id", "caption_en"]).reset_index(drop=True)
    print(f"Dataset   : train={len(df_train)} baris, val={len(df_val)} baris")

    enc = EncoderLazy()

    # 1. Ekstraksi / muat cache embedding yang dibutuhkan model final B1+C1
    e_tr = dengan_cache(cache_dir, "train_gambar.npy", lambda: encode_gambar(enc.gambar, [os.path.join(data_dir, f) for f in df_train["file"]]))
    t_tr_en = dengan_cache(cache_dir, "train_teks_en.npy", lambda: encode_teks(enc.gambar, df_train["caption_en"].tolist()))
    t_tr_b1 = dengan_cache(cache_dir, "train_teks_id_b1.npy", lambda: encode_teks_b1(enc.teks_id, df_train["caption_id"].tolist()))
    t_tr_sub = dengan_cache(cache_dir, "train_sub_caption_id.npy", lambda: encode_teks(enc.teks_id, [ambil_kalimat_inti(c) for c in df_train["caption_id"]]))

    e_val = dengan_cache(cache_dir, "val_gambar.npy", lambda: encode_gambar(enc.gambar, [os.path.join(data_dir, f) for f in df_val["file"]]))
    t_vb1 = dengan_cache(cache_dir, "val_teks_id_b1.npy", lambda: encode_teks_b1(enc.teks_id, df_val["caption_id"].tolist()))

    # 2. Latih model final B1+C1 lintas 5 seed pada train.csv
    print("\n[1/3] Melatih model final B1+C1 (Adapter1Lapis, 5 seed) di CPU...")
    t0 = time.time()
    models_b1c1 = [
        latih_adapter_c1(
            t_tr_b1,
            t_tr_sub,
            e_tr,
            t_tr_en,
            df_train["category"],
            df_train["caption_id"],
            sd,
        )
        for sd in seeds
    ]
    waktu_latih = time.time() - t0
    n_param = sum(p.numel() for p in models_b1c1[0].parameters() if p.requires_grad)
    print(f"  Selesai dalam {waktu_latih:.2f} detik ({n_param:,} parameter/seed)")

    # 3. Verifikasi performa model final pada val.csv (val_full & val_clean)
    print("\n[2/3] Verifikasi model final B1+C1 pada val.csv (arah teks_ID->gambar)...")
    per_seed_val, ens_val = proyeksi_ensemble(models_b1c1, t_vb1)
    mask_clean = ~df_val["caption_id"].isin(set(df_train["caption_id"])).values

    m_seed_full = [hitung_metrik(t @ e_val.T) for t in per_seed_val]
    m_seed_clean = [hitung_metrik(t[mask_clean] @ e_val[mask_clean].T) for t in per_seed_val]
    m_ens_full = hitung_metrik(ens_val @ e_val.T)
    m_ens_clean = hitung_metrik(ens_val[mask_clean] @ e_val[mask_clean].T)

    r1_full_mean = float(np.mean([m["R@1"] for m in m_seed_full]))
    r1_full_std = float(np.std([m["R@1"] for m in m_seed_full], ddof=1))
    r10_full_mean = float(np.mean([m["R@10"] for m in m_seed_full]))
    map_full_mean = float(np.mean([m["mAP@10"] for m in m_seed_full]))
    r1_clean_mean = float(np.mean([m["R@1"] for m in m_seed_clean]))
    r1_clean_std = float(np.std([m["R@1"] for m in m_seed_clean], ddof=1))

    print(
        f"  val_full  (N={len(df_val)}) : 5-seed R@1={r1_full_mean:.4f} ± {r1_full_std:.4f} | "
        f"Ensemble R@1={m_ens_full['R@1']:.4f}, R@5={m_ens_full['R@5']:.4f}, "
        f"R@10={m_ens_full['R@10']:.4f}, mAP@10={m_ens_full['mAP@10']:.4f}"
    )
    print(
        f"  val_clean (N={int(mask_clean.sum())}) : 5-seed R@1={r1_clean_mean:.4f} ± {r1_clean_std:.4f} | "
        f"Ensemble R@1={m_ens_clean['R@1']:.4f}, mAP@10={m_ens_clean['mAP@10']:.4f}"
    )

    # 4. Inferensi satu kali pada bundle-test (tanpa menghitung metrik test)
    jalur_test_csv = None
    baris_prediksi_test = 0
    if test_dir:
        print("\n[3/3] Inferensi satu kali pada bundle-test & validasi format CSV...")
        df_galeri = pd.read_csv(os.path.join(test_dir, "galeri-test.csv"))
        df_kueri = pd.read_csv(os.path.join(test_dir, "kueri-test.csv"))
        e_test = dengan_cache(
            cache_dir,
            "test_gambar.npy",
            lambda: encode_gambar(enc.gambar, [os.path.join(test_dir, f) for f in df_galeri["file"]]),
        )
        col_teks = "teks" if "teks" in df_kueri.columns else "query"
        t_test_b1 = dengan_cache(
            cache_dir,
            "test_kueri_b1.npy",
            lambda: encode_teks_b1(enc.teks_id, df_kueri[col_teks].tolist()),
        )

        _, t_test_ens = proyeksi_ensemble(models_b1c1, t_test_b1)
        sim_test = t_test_ens @ e_test.T
        img_ids = df_galeri["image_id"].tolist()

        baris_sub = []
        for qi, qrow in df_kueri.iterrows():
            urut = np.argsort(-sim_test[qi], kind="stable")[:TOP_K_TEST]
            for r_idx, g_idx in enumerate(urut, start=1):
                baris_sub.append(
                    {
                        "arah": qrow["arah"],
                        "query_id": qrow["query_id"],
                        "rank": r_idx,
                        "hasil_id": img_ids[int(g_idx)],
                    }
                )
        df_sub = pd.DataFrame(baris_sub, columns=["arah", "query_id", "rank", "hasil_id"])
        jalur_test_csv = os.path.join(out_dir, "hasil_test_kelompok_06.csv")
        df_sub.to_csv(jalur_test_csv, index=False, encoding="utf-8")

        # Asersi format ketat sesuai spesifikasi M4/Final
        assert list(df_sub.columns) == ["arah", "query_id", "rank", "hasil_id"], "Header CSV salah"
        assert len(df_sub) == len(df_kueri) * TOP_K_TEST, "Jumlah baris prediksi tidak sesuai"
        assert not df_sub.isna().any().any(), "Terdapat nilai NaN"
        assert set(df_sub["arah"].unique()) == {"teks_ID->gambar"}, "Kolom arah tidak valid"
        assert list(df_sub["query_id"].unique()) == df_kueri["query_id"].tolist(), "Urutan query_id tidak cocok"
        assert set(df_sub["hasil_id"]).issubset(set(img_ids)), "Ada hasil_id di luar galeri-test.csv"
        for qid, sub in df_sub.groupby("query_id", sort=False):
            assert sub["rank"].tolist() == list(range(1, TOP_K_TEST + 1)), f"Rank {qid} tidak 1..10"
            assert sub["hasil_id"].nunique() == TOP_K_TEST, f"Ada hasil_id duplikat pada {qid}"

        baris_prediksi_test = len(df_sub)
        print(f"  Validasi CSV LULUS: {jalur_test_csv} ({baris_prediksi_test} baris prediksi + 1 header)")
    else:
        print("\n[3/3] Folder bundle-test tidak ditemukan; tahap inferensi test dilewati.")

    # Simpan atribusi resmi & log reproduksi model final
    with open(os.path.join(out_dir, "ATRIBUSI_CC_BY_SA_4.0.txt"), "w", encoding="utf-8") as f:
        f.write(ATRIBUSI_TEKS)

    waktu_total = round(time.time() - t_start, 2)
    log_final = {
        "kelompok": "06 · Nala Rupa",
        "model_final": "b1+c1 (normalisasi_teks + 3 templat budaya + Adapter1Lapis ensemble 5 seed)",
        "seed_utama": seed_utama,
        "seeds": seeds,
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "parameter_dilatih_per_seed": n_param,
        "waktu_latih_b1c1_5seed_detik": round(waktu_latih, 2),
        "waktu_total_detik": waktu_total,
        "val_full_5seed": {
            "R@1_mean": round(r1_full_mean, 4),
            "R@1_std": round(r1_full_std, 4),
            "R@10_mean": round(r10_full_mean, 4),
            "mAP@10_mean": round(map_full_mean, 4),
        },
        "val_full_ensemble": {k: round(v, 4) for k, v in m_ens_full.items()},
        "val_clean_5seed": {
            "R@1_mean": round(r1_clean_mean, 4),
            "R@1_std": round(r1_clean_std, 4),
        },
        "val_clean_ensemble": {k: round(v, 4) for k, v in m_ens_clean.items()},
        "csv_test_path": jalur_test_csv,
        "csv_test_baris_prediksi": baris_prediksi_test,
    }
    with open(os.path.join(out_dir, "log_reproduksi_final.json"), "w", encoding="utf-8") as f:
        json.dump(log_final, f, indent=2, ensure_ascii=False)

    print(f"\n=== SELESAI dalam {waktu_total:.2f} detik. Keluaran tersimpan di: {out_dir} ===")


if __name__ == "__main__":
    main()
