#!/usr/bin/env python3
"""
================================================================================
PROYEK AKHIR MULTIMODAL — KELOMPOK 06 (NALA RUPA)
Skrip Reproduksi End-to-End (M1, M2, M3, M4) — CPU-Only & Deterministik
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

Cara menjalankan (dari nol, tanpa GPU):
  python run_all.py --seed 42
  python run_all.py --seed 42 --skip-split-cv   # lewati CV jika CSV sudah ada
================================================================================
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import platform
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


# ---------------------------------------------------------------------------
# Konstanta global (seluruh teks/kamus berasal 100% dari train.csv)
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

PASANGAN_ATRIBUT_RELASI = [
    (r"\bdengan\b", "tanpa"),
    (r"\btanpa\b", "dengan"),
    (r"\bmemakai\b", "tanpa"),
    (r"\bmenggunakan\b", "tanpa"),
    (r"\bberisi\b", "tanpa"),
    (r"\bmerah\b", "biru"),
    (r"\bbiru\b", "merah"),
    (r"\bputih\b", "hitam"),
    (r"\bhitam\b", "putih"),
    (r"\bhijau\b", "kuning"),
    (r"\bkuning\b", "hijau"),
    (r"\bcoklat\b", "putih"),
    (r"\bmembakar\b", "makan"),
    (r"\bmemasak\b", "makan"),
    (r"\bmakan\b", "membakar"),
    (r"\bduduk\b", "berdiri"),
    (r"\bberdiri\b", "duduk"),
    (r"\bmenari\b", "duduk"),
    (r"\bdi atas\b", "di bawah"),
    (r"\bdi bawah\b", "di atas"),
    (r"\bdi depan\b", "di belakang"),
    (r"\bdi belakang\b", "di depan"),
    (r"\bdi dalam\b", "di luar"),
]

# 7 kasus uji diagnostik M3 pada val.csv (telah diverifikasi visual manual)
KASUS_SULIT_M3 = [
    {
        "kode": "K1",
        "jenis": "objek tunggal",
        "file": "images/svl_147562505.jpg",
        "benar_id": "lontong sayur dalam kuah santan",
        "pengecoh_id": "sate kambing bakar di atas arang",
        "benar_en": "lontong sayur in coconut milk soup",
        "pengecoh_en": "grilled mutton satay over charcoal",
    },
    {
        "kode": "K2",
        "jenis": "negasi",
        "file": "images/svl_140083990.jpg",
        "benar_id": "nasi padang dengan perkedel kentang",
        "pengecoh_id": "nasi padang tanpa perkedel kentang",
        "benar_en": "nasi padang with potato perkedel",
        "pengecoh_en": "nasi padang without potato perkedel",
    },
    {
        "kode": "K3",
        "jenis": "atribut",
        "file": "images/svl_141004325.jpg",
        "benar_id": "penari Tari Topeng Ireng berkostum putih dan hijau",
        "pengecoh_id": "penari Tari Topeng Ireng berkostum biru dan merah",
        "benar_en": "Topeng Ireng dancers in white and green costume",
        "pengecoh_en": "Topeng Ireng dancers in blue and red costume",
    },
    {
        "kode": "K4",
        "jenis": "relasi",
        "file": "images/svl_144425148.jpg",
        "benar_id": "seorang penjual sate sedang membakar sate di atas arang",
        "pengecoh_id": "seorang penjual sate sedang makan sate di atas meja",
        "benar_en": "a satay seller is grilling satay on charcoal",
        "pengecoh_en": "a satay seller is eating satay on a table",
    },
    {
        "kode": "K5",
        "jenis": "penanda budaya",
        "file": "images/svl_144425460.jpg",
        "benar_id": "ukiran Rumah Gadang rumah adat Minangkabau Sumatera Barat",
        "pengecoh_id": "pendopo Rumah Joglo rumah adat tradisional Jawa Tengah",
        "benar_en": "carved Rumah Gadang traditional house of Minangkabau West Sumatra",
        "pengecoh_en": "Joglo traditional pavilion house of Central Java",
    },
    {
        "kode": "K6",
        "jenis": "bahasa jawa",
        "file": "images/svl_140084031.jpg",
        "benar_id": "Iki sego goreng abang khas Jawa Timur",
        "pengecoh_id": "Iki sego goreng ijo ambek sambel ijo khas Jawa Timur",
        "benar_en": "This is red fried rice from East Java",
        "pengecoh_en": "This is green fried rice from East Java",
    },
    {
        "kode": "K7",
        "jenis": "typo",
        "file": "images/svl_140084661.jpg",
        "benar_id": "tiga pnari gambyng berpkaian kuniing sdang duduk",
        "pengecoh_id": "tiga pnari gambyng berpkaian ptiih sdang berdiri",
        "benar_en": "three gambyng dncers in yelow clothng sitng",
        "pengecoh_en": "three gambyng dncers in white clothng standng",
    },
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
# Utilitas umum, deteksi jalur, dan pra-pemrosesan teks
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


def buat_hard_negatif(teks: str) -> Tuple[str, bool]:
    s_low = str(teks).lower()
    for pola, ganti in PASANGAN_ATRIBUT_RELASI:
        if re.search(pola, s_low):
            return re.sub(pola, ganti, s_low, count=1), True
    return s_low, False


# ---------------------------------------------------------------------------
# Pemuatan encoder beku & ekstraksi embedding dengan cache
# ---------------------------------------------------------------------------
class EncoderLazy:
    """Memuat encoder CLIP beku hanya jika diperlukan (cache belum ada atau tahap M3)."""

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
# Arsitektur adapter & fungsi pelatihan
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


class AdapterPerbaikan(nn.Module):
    """Pembanding eksperimental b1+c2: residual linear + bottleneck MLP (hidden=128)."""

    def __init__(self, w_awal: np.ndarray, alpha: float = 0.5, hidden: int = 128) -> None:
        super().__init__()
        self.linear = nn.Linear(512, 512, bias=False)
        self.linear.weight.data.copy_(torch.from_numpy(w_awal))
        self.mlp = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 512),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.alpha = alpha
        self.beta = nn.Parameter(torch.tensor(0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = (1.0 - self.alpha) * x + self.alpha * self.linear(x) + self.beta * self.mlp(x)
        return F.normalize(h, p=2, dim=-1)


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


def latih_adapter_c2(
    x_tr: np.ndarray,
    x_sub: np.ndarray,
    x_hn: np.ndarray,
    m_hn: np.ndarray,
    e_tr: np.ndarray,
    ten_tr: np.ndarray,
    kategori_series: pd.Series,
    caption_series: pd.Series,
    seed: int,
    epochs: int = 22,
    lr: float = 2e-3,
    lam: float = 0.45,
    lam_hn: float = 0.12,
    margin: float = 0.03,
) -> AdapterPerbaikan:
    set_seed(seed)
    kat_cnt = kategori_series.value_counts().to_dict()
    bobot = np.array([1.0 / np.sqrt(kat_cnt[k]) for k in kategori_series], dtype=np.float32)
    bobot = bobot / bobot.mean()
    grup, _ = pd.factorize(caption_series.astype(str).str.lower().str.strip())

    w0 = hitung_awal_ridge(x_tr, e_tr, ten_tr)
    ds = TensorDataset(
        torch.from_numpy(x_tr),
        torch.from_numpy(x_sub),
        torch.from_numpy(x_hn),
        torch.from_numpy(m_hn),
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
    mdl = AdapterPerbaikan(w0)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=2e-2)
    mdl.train()
    for _ in range(epochs):
        for xb, xsub, xhn, mhn, eb, enb, gb in loader:
            xb = torch.where(torch.rand(len(xb), 1) < 0.25, xsub, xb)
            tp = mdl(xb)
            tgt = (gb[:, None] == gb[None, :]).float()
            tgt = tgt / tgt.sum(1, keepdim=True)
            lg, len_ = (tp @ eb.T) / TAU_TRAIN, (tp @ enb.T) / TAU_TRAIN
            loss_g = 0.5 * (
                -(tgt * F.log_softmax(lg, 1)).sum(1).mean()
                - (tgt * F.log_softmax(lg.T, 1)).sum(1).mean()
            )
            loss_base = lam * loss_g + (1.0 - lam) * (
                0.5 * (-(tgt * F.log_softmax(len_, 1)).sum(1).mean())
                + 0.5 * (1.0 - (tp * enb).sum(-1)).mean()
            )
            mask = mhn > 0.5
            if mask.any():
                tp_hn = mdl(xhn[mask])
                pos_g, neg_g = (tp[mask] * eb[mask]).sum(-1), (tp_hn * eb[mask]).sum(-1)
                pos_e, neg_e = (tp[mask] * enb[mask]).sum(-1), (tp_hn * enb[mask]).sum(-1)
                loss_hn = 0.5 * F.softplus((neg_g - pos_g + margin) / TAU_TRAIN).mean() + 0.5 * F.softplus(
                    (neg_e - pos_e + margin) / TAU_TRAIN
                ).mean()
                loss = loss_base + lam_hn * loss_hn
            else:
                loss = loss_base
            opt.zero_grad()
            loss.backward()
            opt.step()
    mdl.eval()
    return mdl


# ---------------------------------------------------------------------------
# Metrik evaluasi & bootstrap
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


def hitung_4_arah(t_id: np.ndarray, t_en: np.ndarray, e_img: np.ndarray) -> Dict[str, object]:
    m_t2i_id = hitung_metrik(t_id @ e_img.T)
    m_t2i_en = hitung_metrik(t_en @ e_img.T)
    m_i2t_id = hitung_metrik(e_img @ t_id.T)
    m_i2t_en = hitung_metrik(e_img @ t_en.T)
    return {
        "teks_ID->gambar": m_t2i_id,
        "teks_EN->gambar": m_t2i_en,
        "gambar->teks_ID": m_i2t_id,
        "gambar->teks_EN": m_i2t_en,
        "gap_t2i_poin": round((m_t2i_en["R@1"] - m_t2i_id["R@1"]) * 100.0, 2),
        "gap_i2t_poin": round((m_i2t_en["R@1"] - m_i2t_id["R@1"]) * 100.0, 2),
    }


def proyeksi_ensemble(models: List[nn.Module], x_np: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    x_t = torch.from_numpy(x_np)
    with torch.no_grad():
        per_seed = [m(x_t).numpy() for m in models]
    ens = np.mean(per_seed, axis=0)
    ens = (ens / np.linalg.norm(ens, axis=1, keepdims=True)).astype(np.float32)
    return per_seed, ens


def bootstrap_r1_ci(sim: np.ndarray, seed: int = 42, n_boot: int = 5000) -> Dict[str, float]:
    n = sim.shape[0]
    rank = np.argsort(-sim, axis=1, kind="stable")
    hits_r1 = (rank[:, 0] == np.arange(n)).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = hits_r1[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(hits_r1.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def softmax_1d(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# Tahap M4: Audit leakage & Perbandingan random vs grouped split
# ---------------------------------------------------------------------------
def jalankan_audit_leakage(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    data_dir: str,
    e_tr: np.ndarray,
    e_val: np.ndarray,
    t_tr_id: np.ndarray,
    t_vid: np.ndarray,
    out_dir: str,
) -> Dict[str, object]:
    def _hash_split(df: pd.DataFrame):
        md5s, sha256s, dhashes = [], [], []
        for f in df["file"]:
            p = os.path.join(data_dir, f)
            with open(p, "rb") as fp:
                b = fp.read()
            md5s.append(hashlib.md5(b).hexdigest())
            sha256s.append(hashlib.sha256(b).hexdigest())
            im = Image.open(p).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            arr = np.asarray(im, dtype=np.int16)
            dhashes.append((arr[:, 1:] > arr[:, :-1]).flatten())
        return md5s, sha256s, np.vstack(dhashes)

    tr_md5, tr_sha, tr_dh = _hash_split(df_train)
    va_md5, va_sha, va_dh = _hash_split(df_val)
    near_dh = []
    for j in range(len(df_val)):
        dists = np.sum(tr_dh != va_dh[j], axis=1)
        mi = int(np.argmin(dists))
        if dists[mi] <= 8:
            near_dh.append(
                {
                    "jarak_dhash": int(dists[mi]),
                    "val_file": df_val.loc[j, "file"],
                    "train_file": df_train.loc[mi, "file"],
                }
            )

    max_img = (e_val @ e_tr.T).max(axis=1)
    tr_cap_set = set(df_train["caption_id"])
    exact_cap = df_val["caption_id"].isin(tr_cap_set)

    tr_norm = df_train["caption_id"].astype(str).str.lower().str.strip().tolist()
    va_norm = df_val["caption_id"].astype(str).str.lower().str.strip().tolist()
    tr_norm_set = set(tr_norm)
    near_cap_cnt = 0
    for vc in va_norm:
        if vc in tr_norm_set:
            continue
        best = max(
            (
                difflib.SequenceMatcher(None, vc, tc).ratio()
                for tc in tr_norm
                if abs(len(vc) - len(tc)) / max(len(vc), len(tc), 1) <= 0.35
            ),
            default=0.0,
        )
        if best >= 0.75:
            near_cap_cnt += 1

    max_txt = (t_vid @ t_tr_id.T).max(axis=1)
    audit = {
        "train_baris": int(len(df_train)),
        "val_baris": int(len(df_val)),
        "overlap_file": int(len(set(df_train["file"]) & set(df_val["file"]))),
        "overlap_md5": int(len(set(tr_md5) & set(va_md5))),
        "overlap_sha256": int(len(set(tr_sha) & set(va_sha))),
        "near_dup_dhash_le_8": int(len(near_dh)),
        "near_dup_dhash_contoh": near_dh,
        "near_dup_visual_cos_ge_095": int((max_img >= 0.95).sum()),
        "near_dup_visual_cos_ge_090": int((max_img >= 0.90).sum()),
        "caption_id_identik_baris": int(exact_cap.sum()),
        "caption_id_identik_unik": int(df_val.loc[exact_cap, "caption_id"].nunique()),
        "caption_id_near_difflib_ge_075": int(near_cap_cnt),
        "caption_id_non_exact_cos_ge_098": int(((max_txt >= 0.98) & (~exact_cap.values)).sum()),
        "caption_id_non_exact_cos_ge_095": int(((max_txt >= 0.95) & (~exact_cap.values)).sum()),
    }
    with open(os.path.join(out_dir, "m4_audit_leakage.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    return audit


def buat_grup_kemiripan_train(df_train: pd.DataFrame, e_tr: np.ndarray, t_tr_id: np.ndarray) -> np.ndarray:
    n = len(df_train)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    cap_map: Dict[str, int] = {}
    for i, c in enumerate(df_train["caption_id"].astype(str).str.lower().str.strip()):
        if c in cap_map:
            _union(i, cap_map[c])
        else:
            cap_map[c] = i

    ri, ci = np.where(np.triu((e_tr @ e_tr.T) >= 0.88, 1))
    for a, b in zip(ri, ci):
        _union(int(a), int(b))
    rt, ct = np.where(np.triu((t_tr_id @ t_tr_id.T) >= 0.95, 1))
    for a, b in zip(rt, ct):
        _union(int(a), int(b))
    return np.array([_find(i) for i in range(n)])


def jalankan_perbandingan_split(
    df_train: pd.DataFrame,
    e_tr: np.ndarray,
    t_tr_id: np.ndarray,
    t_tr_en: np.ndarray,
    t_tr_b1: np.ndarray,
    t_tr_sub: np.ndarray,
    t_tr_hn: np.ndarray,
    punya_hn: np.ndarray,
    seed_utama: int,
    seeds: List[int],
    out_dir: str,
    include_bc2: bool = False,
) -> pd.DataFrame:
    n = len(df_train)
    sim_groups = buat_grup_kemiripan_train(df_train, e_tr, t_tr_id)
    cat_groups = pd.factorize(df_train["category"].astype(str))[0]
    skema_list = [
        ("random_5fold", list(KFold(n_splits=5, shuffle=True, random_state=seed_utama).split(np.arange(n)))),
        ("grouped_sim_5fold", list(GroupKFold(n_splits=5).split(np.arange(n), groups=sim_groups))),
        ("grouped_cat_5fold", list(GroupKFold(n_splits=5).split(np.arange(n), groups=cat_groups))),
    ]
    daftar_model = ("b1+c1", "b1+c2") if include_bc2 else ("b1+c1",)
    baris = []
    for nama_skema, folds in skema_list:
        print(f"  [CV] {nama_skema} ...", flush=True)
        fold_base = [hitung_metrik(t_tr_id[va_i] @ e_tr[va_i].T) for _, va_i in folds]
        baris.append(
            {
                "skema": nama_skema,
                "model": "baseline",
                **{f"{k}_mean": round(float(np.mean([m[k] for m in fold_base])), 4) for k in ("R@1", "R@5", "R@10", "mAP@10")},
                **{f"{k}_std": round(float(np.std([m[k] for m in fold_base], ddof=1)), 4) for k in ("R@1", "R@5", "R@10", "mAP@10")},
            }
        )
        for nama_mdl in daftar_model:
            seed_means = []
            for sd in seeds:
                fold_m = []
                for tr_i, va_i in folds:
                    if nama_mdl == "b1+c1":
                        mdl = latih_adapter_c1(
                            t_tr_b1[tr_i],
                            t_tr_sub[tr_i],
                            e_tr[tr_i],
                            t_tr_en[tr_i],
                            df_train.loc[tr_i, "category"],
                            df_train.loc[tr_i, "caption_id"],
                            sd,
                        )
                    else:
                        mdl = latih_adapter_c2(
                            t_tr_b1[tr_i],
                            t_tr_sub[tr_i],
                            t_tr_hn[tr_i],
                            punya_hn[tr_i],
                            e_tr[tr_i],
                            t_tr_en[tr_i],
                            df_train.loc[tr_i, "category"],
                            df_train.loc[tr_i, "caption_id"],
                            sd,
                        )
                    with torch.no_grad():
                        t_va = mdl(torch.from_numpy(t_tr_b1[va_i])).numpy()
                    fold_m.append(hitung_metrik(t_va @ e_tr[va_i].T))
                seed_means.append({k: float(np.mean([m[k] for m in fold_m])) for k in ("R@1", "R@5", "R@10", "mAP@10")})
            ddof_s = 1 if len(seed_means) > 1 else 0
            baris.append(
                {
                    "skema": nama_skema,
                    "model": nama_mdl,
                    **{f"{k}_mean": round(float(np.mean([m[k] for m in seed_means])), 4) for k in ("R@1", "R@5", "R@10", "mAP@10")},
                    **{f"{k}_std": round(float(np.std([m[k] for m in seed_means], ddof=ddof_s)), 4) for k in ("R@1", "R@5", "R@10", "mAP@10")},
                }
            )
    df_out = pd.DataFrame(baris)
    df_out.to_csv(os.path.join(out_dir, "m4_perbandingan_split.csv"), index=False)
    return df_out


# ---------------------------------------------------------------------------
# Alur utama (M1 -> M2 -> M3 -> M4)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduksi end-to-end M1-M4 Kelompok 06 (Nala Rupa) di CPU.")
    parser.add_argument("--seed", type=int, default=42, help="Seed utama (default: 42; 5-seed = [seed..seed+4]).")
    parser.add_argument("--data-dir", type=str, default=None, help="Path folder bundle-mahasiswa.")
    parser.add_argument("--test-dir", type=str, default=None, help="Path folder bundle-test (opsional).")
    parser.add_argument("--cache-dir", type=str, default=None, help="Path folder cache_emb.")
    parser.add_argument("--out-dir", type=str, default="hasil_final", help="Path folder keluaran angka laporan.")
    parser.add_argument("--skip-split-cv", action="store_true", help="Lewati CV random vs grouped jika CSV sudah ada.")
    parser.add_argument("--include-bc2-cv", action="store_true", help="Sertakan pembanding b1+c2 dalam CV 5-fold (lebih lambat).")
    args = parser.parse_args()

    t_start = time.time()
    torch.set_num_threads(4)
    seed_utama = args.seed
    seeds = [seed_utama + i for i in range(5)]
    set_seed(seed_utama)

    data_dir, test_dir, cache_dir, out_dir = deteksi_direktori(
        args.data_dir, args.test_dir, args.cache_dir, args.out_dir
    )
    print(f"=== Reproduksi Final Kelompok 06 (Nala Rupa) | SEED={seed_utama} ({seeds}) ===")
    print(f"DATA_DIR  : {data_dir}")
    print(f"TEST_DIR  : {test_dir or '(tidak ditemukan — inferensi test dilewati)'}")
    print(f"CACHE_DIR : {cache_dir}")
    print(f"OUT_DIR   : {out_dir}")

    df_train = pd.read_csv(os.path.join(data_dir, "train.csv")).dropna(subset=["file", "caption_id", "caption_en"]).reset_index(drop=True)
    df_val = pd.read_csv(os.path.join(data_dir, "val.csv")).dropna(subset=["file", "caption_id", "caption_en"]).reset_index(drop=True)
    print(f"Dataset   : train={len(df_train)} baris, val={len(df_val)} baris")

    enc = EncoderLazy()

    # Siapkan embedding (memakai cache jika sudah tersedia, ekstraksi otomatis jika kosong)
    e_tr = dengan_cache(cache_dir, "train_gambar.npy", lambda: encode_gambar(enc.gambar, [os.path.join(data_dir, f) for f in df_train["file"]]))
    t_tr_id = dengan_cache(cache_dir, "train_teks_id.npy", lambda: encode_teks(enc.teks_id, df_train["caption_id"].tolist()))
    t_tr_en = dengan_cache(cache_dir, "train_teks_en.npy", lambda: encode_teks(enc.gambar, df_train["caption_en"].tolist()))
    t_tr_b1 = dengan_cache(cache_dir, "train_teks_id_b1.npy", lambda: encode_teks_b1(enc.teks_id, df_train["caption_id"].tolist()))
    t_tr_sub = dengan_cache(cache_dir, "train_sub_caption_id.npy", lambda: encode_teks(enc.teks_id, [ambil_kalimat_inti(c) for c in df_train["caption_id"]]))

    hn_hasil = [buat_hard_negatif(t) for t in df_train["caption_id"]]
    punya_hn = dengan_cache(cache_dir, "train_punya_hn.npy", lambda: np.array([1.0 if ok else 0.0 for _, ok in hn_hasil], dtype=np.float32))
    t_tr_hn = dengan_cache(cache_dir, "train_teks_id_b1_hn.npy", lambda: encode_teks_b1(enc.teks_id, [t for t, _ in hn_hasil]))

    e_val = dengan_cache(cache_dir, "val_gambar.npy", lambda: encode_gambar(enc.gambar, [os.path.join(data_dir, f) for f in df_val["file"]]))
    t_vid = dengan_cache(cache_dir, "val_teks_id.npy", lambda: encode_teks(enc.teks_id, df_val["caption_id"].tolist()))
    t_ven = dengan_cache(cache_dir, "val_teks_en.npy", lambda: encode_teks(enc.gambar, df_val["caption_en"].tolist()))
    t_vb1 = dengan_cache(cache_dir, "val_teks_id_b1.npy", lambda: encode_teks_b1(enc.teks_id, df_val["caption_id"].tolist()))

    # ------------------------------------------------------------------
    # TAHAP M1: Baseline 4 arah pada val.csv
    # ------------------------------------------------------------------
    print("\n[M1] Evaluasi baseline pada val.csv (4 arah)...")
    m1_res = hitung_4_arah(t_vid, t_ven, e_val)
    baris_m1 = []
    for arah in ("gambar->teks_ID", "gambar->teks_EN", "teks_ID->gambar", "teks_EN->gambar"):
        m = m1_res[arah]
        baris_m1.append(
            {
                "arah": arah,
                "R@1": round(m["R@1"], 4),
                "R@5": round(m["R@5"], 4),
                "R@10": round(m["R@10"], 4),
                "mAP@10": round(m["mAP@10"], 4),
                "InfoNCE": round(m["InfoNCE"], 4),
            }
        )
    df_m1 = pd.DataFrame(baris_m1)
    df_m1.to_csv(os.path.join(out_dir, "m1_baseline_val.csv"), index=False)
    print(df_m1.to_string(index=False))
    print(f"  Language gap awal: T->I = {m1_res['gap_t2i_poin']:.2f} poin | I->T = {m1_res['gap_i2t_poin']:.2f} poin")

    # ------------------------------------------------------------------
    # TAHAP M2: Varian, Ablation Study (B1 vs C1 vs B1+C1 vs B1+C2) & Biaya
    # ------------------------------------------------------------------
    print("\n[M2] Pelatihan varian & ablation study (5 seed)...")
    m2_b1_res = hitung_4_arah(t_vb1, t_ven, e_val)

    # Varian C1 saja (tanpa B1: melatih Adapter1Lapis langsung pada teks ID mentah)
    t0 = time.time()
    models_c1 = [
        latih_adapter_c1(t_tr_id, t_tr_sub, e_tr, t_tr_en, df_train["category"], df_train["caption_id"], sd)
        for sd in seeds
    ]
    waktu_c1 = time.time() - t0
    per_seed_c1, ens_c1 = proyeksi_ensemble(models_c1, t_vid)

    # Varian B1+C1 (Model Final)
    t0 = time.time()
    models_b1c1 = [
        latih_adapter_c1(t_tr_b1, t_tr_sub, e_tr, t_tr_en, df_train["category"], df_train["caption_id"], sd)
        for sd in seeds
    ]
    waktu_b1c1 = time.time() - t0
    per_seed_b1c1, ens_b1c1 = proyeksi_ensemble(models_b1c1, t_vb1)

    # Varian B1+C2 (Pembanding eksperimental hard-negative)
    t0 = time.time()
    models_b1c2 = [
        latih_adapter_c2(t_tr_b1, t_tr_sub, t_tr_hn, punya_hn, e_tr, t_tr_en, df_train["category"], df_train["caption_id"], sd)
        for sd in seeds
    ]
    waktu_b1c2 = time.time() - t0
    per_seed_b1c2, ens_b1c2 = proyeksi_ensemble(models_b1c2, t_vb1)

    def _ringkas_5seed(per_seed_list: List[np.ndarray]) -> Dict[str, Tuple[float, float]]:
        ms_t2i = [hitung_metrik(t @ e_val.T) for t in per_seed_list]
        ms_i2t = [hitung_metrik(e_val @ t.T) for t in per_seed_list]
        return {
            "id2g_r1": (float(np.mean([m["R@1"] for m in ms_t2i])), float(np.std([m["R@1"] for m in ms_t2i], ddof=1))),
            "id2g_r10": (float(np.mean([m["R@10"] for m in ms_t2i])), float(np.std([m["R@10"] for m in ms_t2i], ddof=1))),
            "id2g_map": (float(np.mean([m["mAP@10"] for m in ms_t2i])), float(np.std([m["mAP@10"] for m in ms_t2i], ddof=1))),
            "g2id_r1": (float(np.mean([m["R@1"] for m in ms_i2t])), float(np.std([m["R@1"] for m in ms_i2t], ddof=1))),
        }

    r_c1 = _ringkas_5seed(per_seed_c1)
    r_b1c1 = _ringkas_5seed(per_seed_b1c1)
    r_b1c2 = _ringkas_5seed(per_seed_b1c2)
    g2en_r1 = m1_res["gambar->teks_EN"]["R@1"]

    df_m2_varian = pd.DataFrame(
        [
            {
                "varian": "Baseline M1",
                "ID->G R@1": f"{m1_res['teks_ID->gambar']['R@1']:.4f}",
                "ID->G R@10": f"{m1_res['teks_ID->gambar']['R@10']:.4f}",
                "G->ID R@1": f"{m1_res['gambar->teks_ID']['R@1']:.4f}",
                "G->EN R@1": f"{g2en_r1:.4f}",
                "mAP@10": f"{m1_res['teks_ID->gambar']['mAP@10']:.4f}",
            },
            {
                "varian": "B1 (Kamus + 3 Templat)",
                "ID->G R@1": f"{m2_b1_res['teks_ID->gambar']['R@1']:.4f}",
                "ID->G R@10": f"{m2_b1_res['teks_ID->gambar']['R@10']:.4f}",
                "G->ID R@1": f"{m2_b1_res['gambar->teks_ID']['R@1']:.4f}",
                "G->EN R@1": f"{g2en_r1:.4f}",
                "mAP@10": f"{m2_b1_res['teks_ID->gambar']['mAP@10']:.4f}",
            },
            {
                "varian": "C1 (Adapter1Lapis, 5 seed)",
                "ID->G R@1": f"{r_c1['id2g_r1'][0]:.4f} ± {r_c1['id2g_r1'][1]:.4f}",
                "ID->G R@10": f"{r_c1['id2g_r10'][0]:.4f} ± {r_c1['id2g_r10'][1]:.4f}",
                "G->ID R@1": f"{r_c1['g2id_r1'][0]:.4f} ± {r_c1['g2id_r1'][1]:.4f}",
                "G->EN R@1": f"{g2en_r1:.4f}",
                "mAP@10": f"{r_c1['id2g_map'][0]:.4f} ± {r_c1['id2g_map'][1]:.4f}",
            },
            {
                "varian": "B1+C1 (Final, 5 seed)",
                "ID->G R@1": f"{r_b1c1['id2g_r1'][0]:.4f} ± {r_b1c1['id2g_r1'][1]:.4f}",
                "ID->G R@10": f"{r_b1c1['id2g_r10'][0]:.4f} ± {r_b1c1['id2g_r10'][1]:.4f}",
                "G->ID R@1": f"{r_b1c1['g2id_r1'][0]:.4f} ± {r_b1c1['g2id_r1'][1]:.4f}",
                "G->EN R@1": f"{g2en_r1:.4f}",
                "mAP@10": f"{r_b1c1['id2g_map'][0]:.4f} ± {r_b1c1['id2g_map'][1]:.4f}",
            },
            {
                "varian": "B1+C2 (Hard-Neg, 5 seed)",
                "ID->G R@1": f"{r_b1c2['id2g_r1'][0]:.4f} ± {r_b1c2['id2g_r1'][1]:.4f}",
                "ID->G R@10": f"{r_b1c2['id2g_r10'][0]:.4f} ± {r_b1c2['id2g_r10'][1]:.4f}",
                "G->ID R@1": f"{r_b1c2['g2id_r1'][0]:.4f} ± {r_b1c2['g2id_r1'][1]:.4f}",
                "G->EN R@1": f"{g2en_r1:.4f}",
                "mAP@10": f"{r_b1c2['id2g_map'][0]:.4f} ± {r_b1c2['id2g_map'][1]:.4f}",
            },
        ]
    )
    df_m2_varian.to_csv(os.path.join(out_dir, "m2_perbandingan_varian.csv"), index=False)

    base_r1 = m1_res["teks_ID->gambar"]["R@1"]
    df_ablation = pd.DataFrame(
        [
            {"konfigurasi": "Baseline M1", "Komponen A (B1)": "Tidak", "Komponen B (C1)": "Tidak", "R@1 (ID->G)": round(base_r1, 4), "selisih_vs_baseline_poin": 0.0},
            {"konfigurasi": "Hanya B1", "Komponen A (B1)": "Ya", "Komponen B (C1)": "Tidak", "R@1 (ID->G)": round(m2_b1_res["teks_ID->gambar"]["R@1"], 4), "selisih_vs_baseline_poin": round((m2_b1_res["teks_ID->gambar"]["R@1"] - base_r1) * 100, 2)},
            {"konfigurasi": "Hanya C1 (5 seed)", "Komponen A (B1)": "Tidak", "Komponen B (C1)": "Ya", "R@1 (ID->G)": round(r_c1["id2g_r1"][0], 4), "selisih_vs_baseline_poin": round((r_c1["id2g_r1"][0] - base_r1) * 100, 2)},
            {"konfigurasi": "B1+C1 (5 seed)", "Komponen A (B1)": "Ya", "Komponen B (C1)": "Ya", "R@1 (ID->G)": round(r_b1c1["id2g_r1"][0], 4), "selisih_vs_baseline_poin": round((r_b1c1["id2g_r1"][0] - base_r1) * 100, 2)},
        ]
    )
    df_ablation.to_csv(os.path.join(out_dir, "m2_ablation_study.csv"), index=False)

    n_param_c1 = sum(p.numel() for p in models_b1c1[0].parameters() if p.requires_grad)
    n_param_c2 = sum(p.numel() for p in models_b1c2[0].parameters() if p.requires_grad)
    df_biaya = pd.DataFrame(
        [
            {"varian": "B1 (Kamus + 3 Templat)", "waktu_latih_5seed_detik": 0.0, "parameter_dilatih": 0, "kompleksitas": "Inferensi 3x teks tanpa latih"},
            {"varian": "C1 (Adapter1Lapis)", "waktu_latih_5seed_detik": round(waktu_c1, 2), "parameter_dilatih": n_param_c1, "kompleksitas": "1 matriks linear 512x512 + Ridge"},
            {"varian": "B1+C1 (Final)", "waktu_latih_5seed_detik": round(waktu_b1c1, 2), "parameter_dilatih": n_param_c1, "kompleksitas": "Prompt B1 + 1 lapis residual"},
            {"varian": "B1+C2 (Hard-Neg)", "waktu_latih_5seed_detik": round(waktu_b1c2, 2), "parameter_dilatih": n_param_c2, "kompleksitas": "Linear + MLP bottleneck + HN loss"},
        ]
    )
    df_biaya.to_csv(os.path.join(out_dir, "m2_biaya_komputasi.csv"), index=False)
    print(df_ablation.to_string(index=False))

    # ------------------------------------------------------------------
    # TAHAP M3: Uji 7 kasus sulit & atribusi CC BY-SA 4.0
    # ------------------------------------------------------------------
    print("\n[M3] Evaluasi 7 kasus sulit diagnostik (TAU=0.07)...")
    semua_q_id = [q for c in KASUS_SULIT_M3 for q in (c["benar_id"], c["pengecoh_id"])]
    q_raw = encode_teks(enc.teks_id, semua_q_id)
    q_b1 = encode_teks_b1(enc.teks_id, semua_q_id)
    _, q_b1c1 = proyeksi_ensemble(models_b1c1, q_b1)
    _, q_b1c2 = proyeksi_ensemble(models_b1c2, q_b1)

    baris_m3 = []
    for idx_c, c in enumerate(KASUS_SULIT_M3):
        hit = df_val.index[df_val["file"] == c["file"]]
        if not len(hit):
            continue
        e_img = e_val[int(hit[0])]
        i_pos, i_neg = 2 * idx_c, 2 * idx_c + 1
        for nama_sys, q_mat in (("baseline", q_raw), ("b1+c1", q_b1c1), ("b1+c2", q_b1c2)):
            s_pos = float(e_img @ q_mat[i_pos])
            s_neg = float(e_img @ q_mat[i_neg])
            prob = softmax_1d(np.array([s_pos, s_neg]) / TAU_TRAIN)
            baris_m3.append(
                {
                    "kode": c["kode"],
                    "file": c["file"],
                    "jenis": c["jenis"],
                    "sistem": nama_sys,
                    "query_benar": c["benar_id"],
                    "query_pengecoh": c["pengecoh_id"],
                    "cos_benar": round(s_pos, 4),
                    "cos_pengecoh": round(s_neg, 4),
                    "P_benar": round(float(prob[0]), 4),
                    "P_pengecoh": round(float(prob[1]), 4),
                    "lolos": bool(s_pos > s_neg),
                }
            )
    df_m3 = pd.DataFrame(baris_m3)
    df_m3.to_csv(os.path.join(out_dir, "m3_kasus_sulit.csv"), index=False)
    for sys_name in ("baseline", "b1+c1", "b1+c2"):
        sub = df_m3[df_m3["sistem"] == sys_name]
        print(f"  {sys_name:8s}: lolos {int(sub['lolos'].sum())}/{len(sub)} kasus")

    with open(os.path.join(out_dir, "ATRIBUSI_CC_BY_SA_4.0.txt"), "w", encoding="utf-8") as f:
        f.write(ATRIBUSI_TEKS)

    # ------------------------------------------------------------------
    # TAHAP M4: Audit leakage, Split CV, Evaluasi Val Lengkap & Test CSV
    # ------------------------------------------------------------------
    print("\n[M4] Menjalankan audit leakage akhir (train vs val)...")
    audit = jalankan_audit_leakage(df_train, df_val, data_dir, e_tr, e_val, t_tr_id, t_vid, out_dir)
    print(
        f"  Overlap file={audit['overlap_file']}, MD5={audit['overlap_md5']}, "
        f"dHash<=8={audit['near_dup_dhash_le_8']}, caption identik={audit['caption_id_identik_baris']} baris"
    )

    jalur_split = os.path.join(out_dir, "m4_perbandingan_split.csv")
    if args.skip_split_cv and os.path.exists(jalur_split):
        df_split = pd.read_csv(jalur_split)
        print(f"[M4] Memuat hasil CV tersimpan: {jalur_split}")
    else:
        print("[M4] Menjalankan CV 5-fold x 5-seed (random vs grouped_sim vs grouped_cat) pada train.csv...", flush=True)
        df_split = jalankan_perbandingan_split(
            df_train,
            e_tr,
            t_tr_id,
            t_tr_en,
            t_tr_b1,
            t_tr_sub,
            t_tr_hn,
            punya_hn,
            seed_utama,
            seeds,
            out_dir,
            include_bc2=args.include_bc2_cv,
        )
    print(df_split.to_string(index=False))

    # Evaluasi val_full (275) & val_clean (264) + bootstrap 95% CI + per kategori + per native_lang
    mask_clean = ~df_val["caption_id"].isin(set(df_train["caption_id"])).values
    val_eval = {
        "baseline_val_full": m1_res,
        "baseline_val_clean": hitung_4_arah(t_vid[mask_clean], t_ven[mask_clean], e_val[mask_clean]),
        "b1c1_5seed_val_full": {
            "R@1_mean": round(r_b1c1["id2g_r1"][0], 4),
            "R@1_std": round(r_b1c1["id2g_r1"][1], 4),
            "R@10_mean": round(r_b1c1["id2g_r10"][0], 4),
            "mAP@10_mean": round(r_b1c1["id2g_map"][0], 4),
        },
        "b1c1_5seed_val_clean": {
            "R@1_mean": round(float(np.mean([hitung_metrik(t[mask_clean] @ e_val[mask_clean].T)["R@1"] for t in per_seed_b1c1])), 4),
            "R@1_std": round(float(np.std([hitung_metrik(t[mask_clean] @ e_val[mask_clean].T)["R@1"] for t in per_seed_b1c1], ddof=1)), 4),
        },
        "b1c1_ensemble_val_full": hitung_4_arah(ens_b1c1, t_ven, e_val),
        "b1c1_ensemble_val_clean": hitung_4_arah(ens_b1c1[mask_clean], t_ven[mask_clean], e_val[mask_clean]),
        "bootstrap_95ci": {
            "baseline_val_full_id2g": bootstrap_r1_ci(t_vid @ e_val.T, seed=seed_utama),
            "b1c1_ens_val_full_id2g": bootstrap_r1_ci(ens_b1c1 @ e_val.T, seed=seed_utama),
        },
    }
    with open(os.path.join(out_dir, "m4_evaluasi_val.json"), "w", encoding="utf-8") as f:
        json.dump(val_eval, f, indent=2, ensure_ascii=False)

    # Per kategori & per native_lang pada val.csv
    sim_base = t_vid @ e_val.T
    sim_ens = ens_b1c1 @ e_val.T
    sim_en = t_ven @ e_val.T
    rank_base = np.argsort(-sim_base, axis=1, kind="stable")
    rank_ens = np.argsort(-sim_ens, axis=1, kind="stable")
    rank_en = np.argsort(-sim_en, axis=1, kind="stable")
    idx_ar = np.arange(len(df_val))
    hit1_base = (rank_base[:, 0] == idx_ar).astype(float)
    hit1_ens = (rank_ens[:, 0] == idx_ar).astype(float)
    hit5_ens = np.any(rank_ens[:, :5] == idx_ar[:, None], axis=1).astype(float)
    hit1_en = (rank_en[:, 0] == idx_ar).astype(float)

    kat_rows = []
    semua_kat = sorted(set(df_train["category"].unique()) | set(df_val["category"].unique()))
    for kat in semua_kat:
        m_v = (df_val["category"] == kat).values
        n_v = int(m_v.sum())
        n_t = int((df_train["category"] == kat).sum())
        kat_rows.append(
            {
                "category": kat,
                "n_val": n_v,
                "R1_base": round(float(hit1_base[m_v].mean()), 4) if n_v else None,
                "R1_b1c1_ens": round(float(hit1_ens[m_v].mean()), 4) if n_v else None,
                "R5_b1c1_ens": round(float(hit5_ens[m_v].mean()), 4) if n_v else None,
                "R1_EN": round(float(hit1_en[m_v].mean()), 4) if n_v else None,
                "n_train": n_t,
                "catatan": "n_val < 15 (jangan disimpulkan tunggal)" if n_v < 15 else "",
            }
        )
    pd.DataFrame(kat_rows).to_csv(os.path.join(out_dir, "m4_per_kategori_val.csv"), index=False)

    if "native_lang" in df_val.columns:
        lang_rows = []
        for lg in sorted(df_val["native_lang"].dropna().unique()):
            m_l = (df_val["native_lang"] == lg).values
            n_l = int(m_l.sum())
            lang_rows.append(
                {
                    "native_lang": lg,
                    "n_val": n_l,
                    "R1_base": round(float(hit1_base[m_l].mean()), 4),
                    "R1_b1c1_ens": round(float(hit1_ens[m_l].mean()), 4),
                    "R1_EN": round(float(hit1_en[m_l].mean()), 4),
                    "catatan": "n_val < 15 (jangan disimpulkan tunggal)" if n_l < 15 else "",
                }
            )
        pd.DataFrame(lang_rows).to_csv(os.path.join(out_dir, "m4_per_native_lang_val.csv"), index=False)

    # Inferensi satu kali pada bundle-test (jika tersedia)
    jalur_test_csv = None
    baris_prediksi_test = 0
    if test_dir:
        print("\n[M4] Menjalankan inferensi satu kali pada bundle-test & validasi format CSV...")
        df_galeri = pd.read_csv(os.path.join(test_dir, "galeri-test.csv"))
        df_kueri = pd.read_csv(os.path.join(test_dir, "kueri-test.csv"))
        e_test = dengan_cache(cache_dir, "test_gambar.npy", lambda: encode_gambar(enc.gambar, [os.path.join(test_dir, f) for f in df_galeri["file"]]))
        col_teks = "teks" if "teks" in df_kueri.columns else "query"
        t_test_b1 = dengan_cache(cache_dir, "test_kueri_b1.npy", lambda: encode_teks_b1(enc.teks_id, df_kueri[col_teks].tolist()))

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

        # Asersi format ketat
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

    waktu_total = round(time.time() - t_start, 2)
    log_final = {
        "kelompok": "06 · Nala Rupa",
        "model_final": "b1+c1 (normalisasi_teks + 3 templat budaya + Adapter1Lapis ensemble 5 seed)",
        "seed_utama": seed_utama,
        "seeds": seeds,
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "waktu_latih_b1c1_5seed_detik": round(waktu_b1c1, 2),
        "waktu_total_detik": waktu_total,
        "r1_baseline_val_full": round(base_r1, 4),
        "r1_b1c1_5seed_val_full": val_eval["b1c1_5seed_val_full"],
        "r1_b1c1_ens_val_full": round(val_eval["b1c1_ensemble_val_full"]["teks_ID->gambar"]["R@1"], 4),
        "r1_b1c1_5seed_val_clean": val_eval["b1c1_5seed_val_clean"],
        "csv_test_path": jalur_test_csv,
        "csv_test_baris_prediksi": baris_prediksi_test,
    }
    with open(os.path.join(out_dir, "log_reproduksi_final.json"), "w", encoding="utf-8") as f:
        json.dump(log_final, f, indent=2, ensure_ascii=False)

    print(f"\n=== SELESAI dalam {waktu_total:.2f} detik. Seluruh keluaran tersimpan di: {out_dir} ===")


if __name__ == "__main__":
    main()
