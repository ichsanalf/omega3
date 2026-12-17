#!/usr/bin/env python3
"""Ekstraksi fitur telur dari foto RGB asli dan mask final kedua metode.

Di G5: python3 -u ekstraksi_18_fitur.py
Letakkan skrip di ~/revisi_18nov, di samping tuning_rembg.py.

Mengikuti bagian 2.4 naskah: GLCM 256 tingkat keabuan, jarak 1, empat arah.
Hitung fitur per arah dari GLCM simetris ternormalisasi, lalu rata-ratakan.
Rujukan perhitungan tekstur per arah: Guyot dkk. (2023), doi:10.5194/amt-16-4571-2023.
Warna memakai mean dan simpangan baku populasi di dalam ROI. Hue OpenCV
dihitung secara linear dalam rentang 0..179, sesuai tabel fitur sebelumnya.
Kelas biasa=0 dan omega=1. Setiap metode menghasilkan tabel tersendiri.
"""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from tuning_rembg import get_photos, load_rgb, png_name


LABELS = {"biasa": 0, "omega": 1}
# metode: kolom konfigurasi apply, kolom laporan apply, nama subfolder, nilai yang dipilih
SETTING = {
    "rembg": ("selected_threshold", "threshold", "threshold", 128),
    "otsu_ellipse": ("selected_median_kernel", "median_kernel", "median", 15),
}
TEXTURE = ["glcm_contrast", "glcm_energy", "glcm_homogeneity",
           "glcm_correlation", "glcm_entropy", "glcm_variance"]
COLOR = [f"{space}_{stat}_{channel}" for space in ("rgb", "hsv")
         for stat in ("mean", "std") for channel in space]
FEATURES = TEXTURE + COLOR
INFO = ["kelas", "label", "filename", "metode", "sumber_mask", "piksel_roi",
        "jumlah_pasangan_glcm", "status", "error"]
LEVELS = np.arange(256, dtype=np.float64)
DIFF2 = np.square(LEVELS[:, None] - LEVELS[None, :])
INVERSE_DIFF = 1.0 / (1.0 + DIFF2)
# (sudut, perubahan baris, perubahan kolom). Baris citra bertambah ke bawah.
DIRECTIONS = ((0, 0, 1), (45, -1, 1), (90, -1, 0), (135, -1, -1))


def applied_inputs(root, photos):
    """Pasangkan kedua laporan apply dan folder mask final ke foto yang sama."""
    photo_keys = {(label, path.name) for label, path in photos}
    inputs = {}
    for method, (config_key, column, prefix, value) in SETTING.items():
        base = root / f"hasil_tuning_{method}"
        config_file = base / "konfigurasi_terpilih.json"
        config = json.loads(config_file.read_text(encoding="utf-8"))
        if config.get(config_key) != value or config.get("complete") is False:
            raise ValueError(f"Periksa mode apply {method} untuk {prefix} {value} di {config_file}")
        report = pd.read_csv(base / "metrik_mask_terpilih_semua_data.csv", keep_default_na=False)
        report = report.set_index(["kelas", "filename"], verify_integrity=True)
        if set(report.index) != photo_keys:
            raise ValueError(f"Daftar foto pada laporan apply {method} berbeda dari folder data.")
        invalid = report[(report["status"] != "ok") | (report[column] != value)]
        if not invalid.empty:
            raise ValueError(f"Hasil apply {method} belum sesuai untuk {invalid.index[0]}.")
        mask_dir = base / "mask_terpilih" / f"{prefix}_{value}"
        inputs[method] = (mask_dir, report.to_dict("index"))
    return inputs


def load_mask(path, image_shape, expected_ratio):
    with Image.open(path) as image:
        if image.mode != "L" or image.size != (image_shape[1], image_shape[0]):
            raise ValueError(f"Format atau ukuran mask tidak sesuai dengan foto: {path}")
        mask = np.array(image)
    if np.any((mask != 0) & (mask != 255)):
        raise ValueError(f"Mask final harus berisi nilai 0 dan 255: {path}")
    pixels = cv2.countNonZero(mask)
    if pixels == 0 or pixels != round(float(expected_ratio) * mask.size):
        raise ValueError(f"Jumlah piksel mask berbeda dari hasil apply atau ROI kosong: {path}")
    return mask, pixels


def texture_at_offset(gray, inside, dy, dx):
    h, w = gray.shape
    y_min, y_max = max(0, -dy), min(h, h - dy)
    x_min, x_max = max(0, -dx), min(w, w - dx)
    start = np.s_[y_min:y_max, x_min:x_max]
    end = np.s_[y_min + dy:y_max + dy, x_min + dx:x_max + dx]
    valid = inside[start] & inside[end]
    codes = gray[start][valid].astype(np.int32)
    if not codes.size:
        raise ValueError(f"ROI tidak memiliki pasangan piksel untuk offset ({dy}, {dx}).")
    codes *= 256
    codes += gray[end][valid]
    counts = np.bincount(codes, minlength=256**2).reshape(256, 256)
    pairs = codes.size  # jumlah pasangan spasial sebelum penambahan transpos
    p = (counts + counts.T) / (2.0 * pairs)
    px = p.sum(axis=1)
    centered = LEVELS - np.sum(px * LEVELS)
    variance = np.sum(px * centered**2)
    # Matriks simetris: marginal baris dan kolom identik. Pada ROI konstan,
    # korelasi diberi nilai 1 sebagaimana konvensi graycoprops.
    covariance = np.sum(p * centered[:, None] * centered[None, :])
    correlation = covariance / variance if variance > 0 else 1.0
    nonzero = p[p > 0]
    features = [np.sum(p * DIFF2), np.sqrt(np.sum(p**2)), np.sum(p * INVERSE_DIFF),
                correlation, -np.sum(nonzero * np.log2(nonzero)), variance]
    return pairs, features


def extract(rgb, mask):
    # Potong hanya untuk menghemat memori. Mask tetap diperiksa pada tiap piksel.
    x, y, w, h = cv2.boundingRect(mask)
    color = rgb[y:y+h, x:x+w]
    roi = mask[y:y+h, x:x+w]
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    inside = roi != 0
    per_angle = []
    for angle, dy, dx in DIRECTIONS:
        pairs, values = texture_at_offset(gray, inside, dy, dx)
        per_angle.append((angle, pairs, values))
    values = np.mean([row[2] for row in per_angle], axis=0).tolist()
    for channels in (color, cv2.cvtColor(color, cv2.COLOR_RGB2HSV)):
        mean, std = cv2.meanStdDev(channels, mask=roi)
        values.extend(mean.ravel())
        values.extend(std.ravel())
    if not np.isfinite(values).all():
        raise ValueError("Salah satu fitur tidak bernilai hingga.")
    return values, per_angle


def run(root, out):
    photos = get_photos(root / "data")
    inputs = applied_inputs(root, photos)
    rows = {method: [] for method in SETTING}
    directions = []
    print(f"{len(photos)} foto | RemBG T=128 | Otsu–Ellipse median 15x15", flush=True)
    for i, (label, photo) in enumerate(photos, 1):
        rgb = load_rgb(photo)
        for method, (folder, report) in inputs.items():
            record = report[label, photo.name]
            fingerprint = record.get("source_sha256")
            if fingerprint and hashlib.sha256(rgb).hexdigest() != fingerprint:
                raise ValueError(f"Piksel foto berubah sejak apply {method}: {photo}")
            mask_path = folder / label / png_name(photo)
            mask, pixels = load_mask(mask_path, rgb.shape, record["clean_area_ratio"])
            try:
                values, per_angle = extract(rgb, mask)
            except (ValueError, cv2.error) as exc:
                raise ValueError(f"{method}, {label}/{photo.name}: {exc}") from exc
            key = dict(kelas=label, label=LABELS[label], filename=photo.name, metode=method)
            rows[method].append(dict(key, sumber_mask=str(mask_path), piksel_roi=pixels,
                                     jumlah_pasangan_glcm=sum(n for _, n, _ in per_angle),
                                     status="berhasil", error="", **dict(zip(FEATURES, values))))
            for angle, pairs, texture in per_angle:
                directions.append(dict(key, sudut_derajat=angle, jarak_piksel=1, tingkat_keabuan=256,
                                       pasangan_valid=pairs, **dict(zip(TEXTURE, texture))))
        if i % 10 == 0 or i == len(photos):
            print(f"{i}/{len(photos)} foto selesai untuk kedua metode", flush=True)

    summary = []
    summary_name = "ringkasan_ekstraksi.csv"
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for method, records in rows.items():
            frame = pd.DataFrame(records, columns=INFO + FEATURES)
            frame.to_csv(stage / f"fitur_18_{method}.csv", index=False)
            for label in ("gabungan", *LABELS):
                part = frame if label == "gabungan" else frame[frame.kelas == label]
                summary.append(dict(metode=method, kelas=label, jumlah_gambar=len(part),
                                    berhasil=len(part), gagal=0, rata_rata_piksel_roi=part.piksel_roi.mean()))
        pd.DataFrame(directions).to_csv(stage / "fitur_glcm_per_sudut.csv", index=False)
        summary_frame = pd.DataFrame(summary)
        summary_frame.to_csv(stage / summary_name, index=False)
        # Ringkasan menandai keluaran yang lengkap dan dipublikasikan terakhir.
        (out / summary_name).unlink(missing_ok=True)
        for file in sorted(stage.glob("fitur_*.csv")):
            file.replace(out / file.name)
        (stage / summary_name).replace(out / summary_name)
    print(summary_frame[["metode", "kelas", "jumlah_gambar", "berhasil", "gagal"]].to_string(index=False))
    print(f"Selesai. Tabel fitur dan ringkasan ada di {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder revisi_18nov yang berisi data dan kedua folder hasil tuning.")
    root = parser.parse_args().project_root.expanduser().resolve()
    out = root / "hasil_ekstraksi_18_fitur"
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    # G5 memakai Linux. Kunci folder hasil sampai empat tabel selesai ditulis.
    with (out / ".ekstraksi.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Ekstraksi lain sedang memakai {out}")
        run(root, out)


if __name__ == "__main__":
    main()
