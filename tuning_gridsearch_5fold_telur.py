#!/usr/bin/env python3
"""Grid Search 5-fold per ID telur: SVM, Random Forest, XGBoost; Otsu–Ellipse vs RemBG.

Jalankan di folder ~/revisi_18nov:
    python3 -u tuning_gridsearch_5fold_telur.py

Input:
    hasil_ekstraksi_18_fitur/fitur_18_otsu_ellipse.csv
    hasil_ekstraksi_18_fitur/fitur_18_rembg.csv
    split_per_telur/pemetaan_foto_telur.csv

Keluaran (tidak menjalankan uji TEST):
    hasil_tuning_gridsearch_5fold/
       ringkasan_enam_konfigurasi.csv
       best_hyperparameters.json
       run_manifest.json
       lengkap_cv_<metode>_<model>.csv (semua kombinasi)
       best_fold_<metode>_<model>.csv (akurasi 5 fold)
       model_<metode>_<model>.joblib (fit hanya pada 540 foto pengembangan)

Prinsip:
  - Identitas foto berdasar (kelas, filename), 3 foto per butir tidak dipisah.
  - Fold validasi 1..5 dibaca dari pemetaan tetap, TANPA diundi ulang.
  - 20 butir / 60 foto TEST tidak pernah dimasukkan ke pelatihan/CV.
  - StandardScaler dilatih *di dalam setiap fold* melalui Pipeline untuk SVM.
  - Mean CV accuracy menjadi metrik utama, macro F1 pemecah seri.
  - Tidak ada metrik TEST yang dihitung atau digunakan saat memilih model.

Paket: numpy, pandas, scipy, scikit-learn, xgboost, joblib.
Grid kandidat mempertahankan Table 2 manuskrip penelitian.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, PredefinedSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

SEED = 42
METHODS = ("otsu_ellipse", "rembg")
FEATURES = (
    "glcm_contrast", "glcm_energy", "glcm_homogeneity", "glcm_correlation",
    "glcm_entropy", "glcm_variance",
    "rgb_mean_r", "rgb_mean_g", "rgb_mean_b",
    "rgb_std_r", "rgb_std_g", "rgb_std_b",
    "hsv_mean_h", "hsv_mean_s", "hsv_mean_v",
    "hsv_std_h", "hsv_std_s", "hsv_std_v",
)
KEYS = ["kelas", "filename"]
GRID = {
    "svm": {"svm__C": [0.1, 1, 10, 100], "svm__gamma": [0.001, 0.01, 0.1, 1]},
    "rf": {"n_estimators": [50, 100, 200, 500], "max_depth": [5, 10, 20, None],
           "min_samples_split": [2, 5]},
    "xgboost": {"n_estimators": [50, 100, 200], "max_depth": [3, 6],
                "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0]},
}
MODEL_ORDER = ("svm", "rf", "xgboost")
LABELS = {"biasa": 0, "omega": 1}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def estimator(which):
    if which == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=False, random_state=SEED))
        ])
    if which == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=1)
    if which == "xgboost":
        return XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            random_state=SEED, tree_method="hist", n_jobs=1,
            verbosity=0,
        )
    raise ValueError(which)


def read_mapping(path):
    p = pd.read_csv(path, encoding="utf-8-sig", dtype={"id_telur": str})
    needed = set(KEYS + ["id_telur", "posisi_foto", "bagian", "fold_validasi", "split_awal"])
    if not needed.issubset(p.columns):
        raise ValueError(f"Kolom pemetaan kurang: {needed - set(p.columns)}")
    if len(p) != 600 or p.duplicated(KEYS).any() or p[KEYS + ["id_telur"]].isna().any().any():
        raise ValueError("Pemetaan tidak memuat tepat 600 foto unik / identitas lengkap.")
    if p["kelas"].value_counts().to_dict() != {"biasa": 300, "omega": 300}:
        raise ValueError("Pemetaan harus berisi 300 foto per kelas.")
    if p.groupby("id_telur").size().ne(3).any() or p.id_telur.nunique() != 200:
        raise ValueError("Setiap satu dari 200 ID telur harus terdiri atas 3 foto.")
    if p.groupby("id_telur").kelas.nunique().ne(1).any():
        raise ValueError("Satu ID telur tidak boleh punya dua kelas.")
    if p.groupby("id_telur").posisi_foto.apply(lambda x: set(x) == {"atas", "samping", "bawah"}).eq(False).any():
        raise ValueError("Setiap ID telur harus memiliki foto atas/samping/bawah.")
    if p.groupby("id_telur").bagian.nunique().ne(1).any():
        raise ValueError("Ada telur yang menyeberang antara data pengembangan dan TEST.")
    if p.groupby("id_telur").split_awal.nunique().ne(1).any():
        raise ValueError("Ada telur yang menyeberang antar kelompok split_awal.")
    dev = p[p.bagian.eq("pengembangan")]
    test = p[p.bagian.eq("uji")]
    if len(dev) != 540 or len(test) != 60 or dev.id_telur.nunique() != 180 or test.id_telur.nunique() != 20:
        raise ValueError("Pembagian tidak 540 pengembangan + 60 TEST menurut ID telur.")
    if p.loc[p.bagian.eq("uji"), "fold_validasi"].notna().any():
        raise ValueError("TEST tidak boleh memiliki fold_validasi.")
    if dev.fold_validasi.isna().any() or not dev.fold_validasi.isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Data pengembangan wajib memiliki fold 1-5.")
    if dev.groupby("id_telur").fold_validasi.nunique().ne(1).any():
        raise ValueError("Satu ID telur terpisah ke beberapa fold.")
    counts = dev.groupby(["fold_validasi", "kelas"]).id_telur.nunique()
    if any(counts.get((i, cls), -1) != 18 for i in range(1, 6) for cls in LABELS):
        raise ValueError(f"Fold tidak seimbang 18 telur per kelas: {counts.to_dict()}")
    return p


def read_features(path, method, p):
    d = pd.read_csv(path)
    need = set(KEYS + ["label", "metode", "status"] + list(FEATURES))
    if not need.issubset(d.columns):
        raise ValueError(f"{path}: kolom kurang {need - set(d.columns)}")
    if d.duplicated(KEYS).any() or len(d) != len(p):
        raise ValueError(f"{path}: jumlah/identitas foto bermasalah")
    if not (d.metode.eq(method) & d.status.eq("berhasil") & d.label.eq(d.kelas.map(LABELS))).all():
        raise ValueError(f"{path}: label, status, atau metode tidak sesuai")
    if set(map(tuple, d[KEYS].to_numpy())) != set(map(tuple, p[KEYS].to_numpy())):
        raise ValueError(f"{path}: nama foto tidak cocok dengan pemetaan")
    features = d[list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path}: fitur mengandung NaN atau inf")
    # Merger hanya untuk memilih 540 development; fitur 60 TEST tidak dikirim ke model.
    merged = p.merge(d[KEYS + ["label"] + list(FEATURES)], on=KEYS,
                     how="left", validate="one_to_one", sort=False)
    if merged[list(FEATURES)].isna().any().any():
        raise ValueError(f"{path}: merge fitur gagal")
    dev = merged[merged.bagian.eq("pengembangan")].copy().reset_index(drop=True)
    return dev


def run(root, out, methods, models, n_jobs):
    pfile = root / "split_per_telur" / "pemetaan_foto_telur.csv"
    p = read_mapping(pfile)
    hashes = {"pemetaan_foto_telur.csv": digest(pfile)}
    score = {"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc"}
    summary = []
    best = {}
    for method in methods:
        file = root / "hasil_ekstraksi_18_fitur" / f"fitur_18_{method}.csv"
        hashes[file.name] = digest(file)
        data = read_features(file, method, p)
        X = data[list(FEATURES)].to_numpy(dtype=np.float64)
        y = data.label.to_numpy(dtype=int)
        # Menerapkan tepat assignment fold yang sebelumnya dibuat di split_per_telur.py.
        folds = data.fold_validasi.to_numpy(dtype=int) - 1
        predefined = PredefinedSplit(test_fold=folds)
        for i, (train_idx, valid_idx) in enumerate(predefined.split(), 1):
            if not set(data.iloc[train_idx].id_telur).isdisjoint(set(data.iloc[valid_idx].id_telur)):
                raise AssertionError("Kebocoran ID telur antara train dan validasi")
            for cls in [0, 1]:
                if (y[valid_idx] == cls).sum() != 54:
                    raise AssertionError(f"Fold {i} harus berisi 54 foto kelas {cls}")
        for model in models:
            label = f"{method}_{model}"
            grid = GRID[model]
            print(f"\n[{label}] {len(ParameterGrid(grid))} kombinasi × 5 fold", flush=True)
            gs = GridSearchCV(
                estimator(model), grid, scoring=score, refit="accuracy", cv=predefined,
                n_jobs=n_jobs, error_score="raise", return_train_score=True,
                verbose=0,
            )
            gs.fit(X, y)
            frame = pd.DataFrame(gs.cv_results_)
            frame.insert(0, "metode", method)
            frame.insert(1, "model", model)
            frame.to_csv(out / f"lengkap_cv_{label}.csv", index=False)
            idx = gs.best_index_
            fold_table = pd.DataFrame({
                "fold": range(1, 6),
                "akurasi_validasi": [float(frame.loc[idx, f"split{k}_test_accuracy"]) for k in range(5)],
                "f1_macro_validasi": [float(frame.loc[idx, f"split{k}_test_f1_macro"]) for k in range(5)],
                "roc_auc_validasi": [float(frame.loc[idx, f"split{k}_test_roc_auc"]) for k in range(5)],
                "telur_latih": [144]*5, "telur_validasi": [36]*5,
                "foto_latih": [432]*5, "foto_validasi": [108]*5,
            })
            fold_table.to_csv(out / f"best_fold_{label}.csv", index=False)
            params = gs.best_params_
            acc = float(frame.loc[idx, "mean_test_accuracy"])
            f1 = float(frame.loc[idx, "mean_test_f1_macro"])
            auc = float(frame.loc[idx, "mean_test_roc_auc"])
            summary.append({
                "metode": method, "model": model,
                "jumlah_kombinasi": len(ParameterGrid(grid)),
                "rata_rata_akurasi_cv": acc,
                "sd_akurasi_cv": float(frame.loc[idx,"std_test_accuracy"]),
                "rata_rata_f1_macro_cv": f1,
                "rata_rata_roc_auc_cv": auc,
                "parameter_terpilih": json.dumps(params, ensure_ascii=False, sort_keys=True),
            })
            best[label] = {"best_params": params,
                           "mean_cv_accuracy": acc,
                           "sd_cv_accuracy": float(frame.loc[idx,"std_test_accuracy"]),
                           "mean_cv_f1_macro": f1,
                           "mean_cv_roc_auc": auc}
            joblib.dump(gs.best_estimator_, out / f"model_{label}.joblib", compress=3)
            print(f"  CV accuracy = {acc:.5f} ± {float(frame.loc[idx,'std_test_accuracy']):.5f} | "
                  f"F1_macro={f1:.5f} | params={params}", flush=True)
    table = pd.DataFrame(summary).sort_values(
        ["rata_rata_akurasi_cv", "rata_rata_f1_macro_cv"], ascending=False, kind="stable")
    table.to_csv(out / "ringkasan_enam_konfigurasi.csv", index=False)
    chosen = table.iloc[0]
    all_best = {"selection_criterion": "mean 5-fold CV accuracy; tie: macro F1; then prior order",
                "selected_method": chosen.metode, "selected_model": chosen.model,
                "selected_mean_cv_accuracy": float(chosen.rata_rata_akurasi_cv),
                "note": "Semua model dilatih di 540 foto development; TEST 60 foto tidak dievaluasi.",
                "six_configurations": best}
    (out / "best_hyperparameters.json").write_text(json.dumps(all_best, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version, "platform": platform.platform(),
                "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                "seed": SEED, "features": list(FEATURES), "models": list(models),
                "cv_type": "PredefinedSplit from fold_validasi per egg",
                "metric_for_tuning": "mean validation accuracy",
                "folds": 5, "n_development_eggs": 180, "n_development_images": 540,
                "n_test_eggs_excluded": 20, "n_test_images_excluded": 60,
                "grid": GRID, "sha256_sources": hashes}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),encoding="utf-8")
    print("\n=== Ringkasan 6 konfigurasi ===")
    print(table[["metode", "model", "rata_rata_akurasi_cv", "sd_akurasi_cv", "rata_rata_f1_macro_cv"]].to_string(index=False))
    print("\nKonfigurasi CV terbaik:", chosen.metode, chosen.model)
    print("Tidak ada evaluasi pada TEST. Simpan hasil uji akhir sampai model dan tabel dibekukan.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=list(MODEL_ORDER))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()
    out = args.output.expanduser().resolve() if args.output else root / "hasil_tuning_gridsearch_5fold"
    out.mkdir(parents=True, exist_ok=True)
    run(root, out, args.methods, args.models, args.n_jobs)


if __name__ == "__main__":
    main()
