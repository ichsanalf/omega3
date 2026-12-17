#!/usr/bin/env python3
"""Buat satu pembagian per butir untuk Otsu–Ellipse dan RemBG di G5.

Jalankan dari ~/revisi_18nov: python3 -u split_per_telur.py
Keluaran: split_per_telur/pemetaan_foto_telur.csv

Urutan akuisisi yang dikonfirmasi pemilik data: atas, samping, bawah,
lalu butir berikutnya dalam setiap kelas. Nomor kamera dapat melompat.
Setiap tiga foto yang tersimpan harus merupakan satu rangkaian lengkap.
"""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


SEED = 42
KUNCI = ["kelas", "filename"]
LABEL = {"biasa": 0, "omega": 1}
POSISI = ("atas", "samping", "bawah")


def baca_foto(folder, metode):
    path = folder / f"fitur_18_{metode}.csv"
    data = pd.read_csv(path, usecols=KUNCI + ["label", "metode", "status"])
    if data[KUNCI].isna().any().any() or data.duplicated(KUNCI).any():
        raise ValueError(f"Identitas foto kosong atau berulang di {path}")
    if not (data.metode.eq(metode) & data.status.eq("berhasil") &
            data.label.eq(data.kelas.map(LABEL))).all():
        raise ValueError(f"Periksa metode, label, dan status ekstraksi di {path}")
    return data[KUNCI].sort_values(KUNCI).reset_index(drop=True)


def petakan_telur(foto):
    foto = foto.copy()
    if foto.kelas.value_counts().to_dict() != {"biasa": 300, "omega": 300}:
        raise ValueError("Dataset ini seharusnya berisi 300 foto biasa dan 300 foto omega.")
    nomor = foto.filename.str.extract(r"(?i)^IMG_(\d+)\.jpe?g$", expand=False)
    if nomor.isna().any():
        raise ValueError(f"Nomor kamera tidak terbaca: {foto.loc[nomor.isna(), 'filename'].iloc[0]}")
    foto["nomor_kamera"] = nomor.astype(int)
    if foto.duplicated(["kelas", "nomor_kamera"]).any():
        raise ValueError("Ada nomor kamera ganda dalam satu kelas. Periksa urutan pemotretan.")
    foto = foto.sort_values(["kelas", "nomor_kamera"]).reset_index(drop=True)
    urutan = foto.groupby("kelas").cumcount()
    nomor_telur = (urutan // 3 + 1).astype(str).str.zfill(3)
    foto["id_telur"] = foto.kelas + "_" + nomor_telur
    foto["posisi_foto"] = urutan.mod(3).map(dict(enumerate(POSISI)))
    return foto.drop(columns="nomor_kamera")


def bagi_per_telur(foto):
    # Satu baris per butir saat mengundi. Tiga fotonya mewarisi hasil yang sama.
    telur = foto[["id_telur", "kelas"]].drop_duplicates().set_index("id_telur")
    development, test = train_test_split(
        telur, test_size=20, stratify=telur.kelas, random_state=SEED,
    )
    development = development.sort_index()
    train_awal, validation_awal = train_test_split(
        development, test_size=20, stratify=development.kelas, random_state=SEED,
    )
    telur.loc[train_awal.index, "split_awal"] = "train"
    telur.loc[validation_awal.index, "split_awal"] = "validation"
    telur.loc[test.index, "split_awal"] = "test"
    telur["bagian"] = telur.split_awal.map(
        {"train": "pengembangan", "validation": "pengembangan", "test": "uji"}
    )
    telur["fold_validasi"] = pd.Series(pd.NA, index=telur.index, dtype="Int64")
    pembagi = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, validasi) in enumerate(pembagi.split(development, development.kelas), 1):
        telur.loc[development.index[validasi], "fold_validasi"] = fold
    return foto.join(telur.drop(columns="kelas"), on="id_telur", validate="many_to_one")


def simpan(peta, tujuan):
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=tujuan.parent) as tmp:
        lengkap = Path(tmp) / tujuan.name
        peta.to_csv(lengkap, index=False, encoding="utf-8-sig")
        try:
            os.link(lengkap, tujuan)
        except FileExistsError:
            if lengkap.read_bytes() != tujuan.read_bytes():
                raise FileExistsError(f"{tujuan} sudah berisi pembagian berbeda. Periksa kedua versi.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().project_root.expanduser().resolve()
    folder = root / "hasil_ekstraksi_18_fitur"
    foto = baca_foto(folder, "rembg")
    if not foto.equals(baca_foto(folder, "otsu_ellipse")):
        raise ValueError("Kelas dan nama foto di kedua CSV ekstraksi harus cocok.")
    peta = bagi_per_telur(petakan_telur(foto))
    tujuan = root / "split_per_telur" / "pemetaan_foto_telur.csv"
    simpan(peta, tujuan)
    print(peta.groupby(["bagian", "kelas"]).agg(butir=("id_telur", "nunique"),
                                                foto=("filename", "size")).to_string())
    print("\nJumlah butir validasi per kelas di setiap fold:")
    print(peta.groupby(["fold_validasi", "kelas"]).id_telur.nunique().unstack().to_string())
    print(f"\nTersimpan di {tujuan}")


if __name__ == "__main__":
    main()
