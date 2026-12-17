#!/usr/bin/env python3
"""Bandingkan tiga ambang RemBG pada foto di data/biasa dan data/omega.

Tuning: python3 -u tuning_rembg.py --mode tuning
Apply:  python3 -u tuning_rembg.py --mode apply --selected-threshold N
Ganti N dengan salah satu ambang yang telah dibandingkan dan dipilih.

Model U²-Net: Qin et al. (2020), doi:10.1016/j.patcog.2020.107404.
Penggunaan rembg pada citra in-ovo: Khoironi et al. (2026),
doi:10.30871/jaic.v10i4.13752. Implementasi: github.com/danielgatis/rembg.
Ambang 64/128/192 dan pengisian kontur adalah rancangan penelitian ini.

Tabel 4 memakai mask biner sebelum pemilihan kontur. Mask untuk ekstraksi
fitur adalah isian kontur luar terbesar. Semua ukuran memakai resolusi asli
setelah orientasi EXIF diterapkan. Tahap ini tidak membagi dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, PngImagePlugin

LABELS = ("biasa", "omega")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_THRESHOLDS = (64, 128, 192)
METRICS = ("n_components", "noise_area_ratio", "area_ratio",
           "largest_component_fraction", "border_touch", "clean_area_ratio",
           "clean_border_touch", "empty_mask")
METHOD = "rembg-u2net-raw8-largest-filled-external-contour-v1"


def parse_args():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=base / "data")
    p.add_argument("--output", type=Path, default=base / "hasil_tuning_rembg")
    p.add_argument("--mode", choices=("tuning", "apply"), default="tuning")
    p.add_argument("--thresholds", default="64,128,192", help="Tiga ambang berbeda (1..255) untuk tuning")
    p.add_argument("--selected-threshold", type=int, help="Ambang yang dipilih setelah tuning")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--panel-per-class", type=int, default=12)
    p.add_argument("--priority-per-class", type=int, default=10)
    p.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    a = p.parse_args()
    try:
        a.thresholds = sorted(int(v.strip()) for v in a.thresholds.split(","))
    except ValueError:
        p.error("--thresholds harus berisi tiga bilangan bulat yang dipisahkan koma.")
    if len(a.thresholds) != 3 or len(set(a.thresholds)) != 3 or not all(1 <= t <= 255 for t in a.thresholds):
        p.error("Gunakan tiga ambang berbeda dalam rentang 1..255.")
    if (a.mode == "apply") != (a.selected_threshold is not None):
        p.error("--selected-threshold dipakai hanya pada --mode apply dan wajib di mode itu.")
    if min(a.panel_per_class, a.priority_per_class) < 0:
        p.error("Jumlah panel harus nol atau lebih.")
    return a


def png_name(photo):
    return f"{photo.stem}__{photo.suffix[1:].lower()}.png"


def get_photos(root):
    items = []
    for label in LABELS:
        folder = root / label
        files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS),
                       key=lambda p: (p.name.casefold(), p.name))
        if not files:
            raise ValueError(f"Tidak ada foto di {folder}")
        if len({png_name(p) for p in files}) != len(files):
            raise ValueError(f"Dua foto akan memakai nama mask yang sama di {folder}")
        items.extend((label, photo) for photo in files)
    return items


def load_rgb(photo):
    with Image.open(photo) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8)


def write_file(path, writer):
    """Ganti file hasil hanya sesudah penulisan lengkap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_png(image, path, info=None):
    write_file(path, lambda dest: image.save(dest, format="PNG", pnginfo=info))


def save_csv(frame, path):
    write_file(path, lambda dest: frame.to_csv(dest, index=False))


def save_json(data, path):
    write_file(path, lambda dest: dest.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"))


def get_score(rgb, dest, fingerprint, engine, session, remove):
    """Pakai cache hanya untuk piksel RGB, ukuran dan implementasi yang sama."""
    if dest.is_file():
        try:
            with Image.open(dest) as im:
                if (im.mode == "L" and im.size == (rgb.shape[1], rgb.shape[0])
                        and im.info.get("source_sha256") == fingerprint and im.info.get("engine") == engine):
                    return np.array(im)
        except OSError:
            pass
    if session is None:
        raise ValueError(f"Peta skor hasil tuning tidak cocok atau tidak lengkap: {dest}. Jalankan tuning kembali.")
    im = remove(Image.fromarray(rgb), session=session, only_mask=True,
                alpha_matting=False, post_process_mask=False)
    if im.mode != "L" or im.size != (rgb.shape[1], rgb.shape[0]):
        raise ValueError("Ukuran atau format peta skor U²-Net tidak sesuai dengan foto RGB.")
    info = PngImagePlugin.PngInfo()
    info.add_text("source_sha256", fingerprint)
    info.add_text("engine", engine)
    save_png(im, dest, info)
    return np.array(im)


def touches_edge(mask):
    return int(any(edge.any() for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])))


def analyze(score, threshold):
    raw = cv2.inRange(score, threshold, 255)  # batas bawah inklusif, termasuk piksel tepat T
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    del labels
    areas = stats[1:, cv2.CC_STAT_AREA]
    foreground = int(areas.sum(dtype=np.int64))
    main_pixels = int(areas.max()) if areas.size else 0

    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final = np.zeros_like(raw)
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) > 0:
            cv2.drawContours(final, [biggest], -1, 255, cv2.FILLED)

    kept = cv2.countNonZero(final)
    metrics = {
        "n_components": count - 1,
        "noise_area_ratio": (foreground - main_pixels) / foreground if foreground else np.nan,
        "area_ratio": foreground / raw.size,
        "largest_component_fraction": main_pixels / foreground if foreground else np.nan,
        "border_touch": touches_edge(raw),
        "clean_area_ratio": kept / raw.size,
        "clean_border_touch": touches_edge(final),
        "empty_mask": int(kept == 0),
    }
    return raw, final, metrics


def summarize(frame):
    rows = []
    for label in ("gabungan", *LABELS):
        part = frame if label == "gabungan" else frame[frame.kelas == label]
        for t, group in part.groupby("threshold", sort=True):
            measured = group[group.status.isin(("ok", "empty_mask"))]
            row = dict(kelas=label, threshold=int(t), n_images=len(group), n_measured=len(measured),
                       n_success=int((group.status == "ok").sum()), n_failed=len(group) - len(measured),
                       n_empty=int((group.status == "empty_mask").sum()),
                       n_fragment_ratio_defined=int(measured.noise_area_ratio.count()))
            for col in METRICS:
                row["mean_" + col] = measured[col].mean()
                row["median_" + col] = measured[col].median()
            rows.append(row)
    return pd.DataFrame(rows)


def draw_panel(rgb, score, masks, dest):
    """Atas: RGB asli dan tiga ROI final. Bawah: peta skor dan tiga mask mentah."""
    cell_w, cell_h, caption = 310, 320, 27
    page = Image.new("RGB", (cell_w * (1 + len(masks)), 2 * (cell_h + caption)), "white")
    draw = ImageDraw.Draw(page)
    sampling = getattr(Image, "Resampling", Image)

    def put(col, row, title, img, method):
        img = img.copy()
        img.thumbnail((cell_w - 12, cell_h - 6), method)
        y = row * (cell_h + caption)
        draw.text((col * cell_w + 8, y + 6), title, fill="black")
        page.paste(img, (col * cell_w + (cell_w - img.width) // 2,
                         y + caption + (cell_h - img.height) // 2))

    original = Image.fromarray(rgb)
    put(0, 0, "Original", original, sampling.LANCZOS)
    put(0, 1, "U2-Net score (0-255)", Image.fromarray(score), sampling.LANCZOS)
    for col, (t, final_path) in enumerate(masks.items(), 1):
        with Image.open(final_path) as final:
            cutout = Image.new("RGB", original.size, "white")
            cutout.paste(original, (0, 0), final)
        put(col, 0, f"T = {t} | final ROI", cutout, sampling.LANCZOS)
        raw = Image.fromarray(cv2.inRange(score, t, 255))
        put(col, 1, f"T = {t} | before contour selection", raw, sampling.NEAREST)
    save_png(page, dest)


def create_panels(frame, thresholds, root, out, args):
    good = frame[frame.status.isin(("ok", "empty_mask"))]
    wide = good.pivot(index=["kelas", "filename"], columns="threshold", values="area_ratio")
    wide = wide.reindex(columns=thresholds).dropna()
    delta = (wide.max(axis=1) - wide.min(axis=1)).rename("delta_area_ratio").reset_index()
    delta = delta.sort_values(["delta_area_ratio", "kelas", "filename"], ascending=[False, True, True])
    save_csv(delta, out / "prioritas_perubahan_area.csv")
    rng = random.Random(args.seed + 89)
    picks = []
    rubric = []
    for label in LABELS:
        ranked = delta.loc[delta.kelas == label, "filename"].tolist()
        sampled = rng.sample(sorted(ranked), min(args.panel_per_class, len(ranked)))
        for name in dict.fromkeys(sampled + ranked[:args.priority_per_class]):
            photo = root / label / name
            dest_name = png_name(photo)
            score_path = out / "cache_alpha_u2net" / label / dest_name
            with Image.open(score_path) as im:
                score = np.array(im)
            masks = {t: out / "mask_tuning" / f"threshold_{t}" / label / dest_name for t in thresholds}
            draw_panel(load_rgb(photo), score, masks, out / "panel_visual" / label / dest_name)
            picks.append((label, name, "acak" if name in sampled else "sensitif_threshold"))
            rubric.extend((label, name, t, "", "", "", "") for t in thresholds)
    save_csv(pd.DataFrame(picks, columns=["kelas", "filename", "reason"]), out / "manifest_panel_visual.csv")
    cols = ["kelas", "filename", "threshold", "cakupan_telur_0_sampai_2", "latar_terbuang_0_sampai_2",
            "bentuk_batas_0_sampai_2", "catatan"]
    save_csv(pd.DataFrame(rubric, columns=cols), out / "penilaian_visual_template.csv")


def main():
    args = parse_args()
    root, out = (p.expanduser().resolve() for p in (args.data_root, args.output))
    items = get_photos(root)
    out.mkdir(parents=True, exist_ok=True)
    tuning = args.mode == "tuning"
    thresholds = args.thresholds if tuning else [args.selected_threshold]
    counts = {label: sum(entry[0] == label for entry in items) for label in LABELS}
    print(f"Sumber {root} | gambar {counts} | ambang {thresholds} | hasil {out}", flush=True)

    tune_config = out / "konfigurasi_tuning.json"
    selected_config = out / "konfigurasi_terpilih.json"
    manifest = pd.DataFrame([(label, p.name) for label, p in items], columns=["kelas", "filename"])
    previous_hashes = {}
    if not tuning:
        if not tune_config.is_file():
            raise SystemExit("Jalankan mode tuning di folder hasil ini dahulu.")
        config = json.loads(tune_config.read_text(encoding="utf-8"))
        if config.get("method") != METHOD or not config.get("complete"):
            raise SystemExit("Hasil tuning revisi yang lengkap belum tersedia di folder ini.")
        if args.selected_threshold not in config["thresholds"]:
            raise SystemExit(f"Ambang yang diuji: {config['thresholds']}")
        old = pd.read_csv(out / "metrik_tiga_threshold_per_gambar.csv", keep_default_na=False)
        chosen = old[old.threshold == args.selected_threshold]
        previous_hashes = {(r.kelas, r.filename): r.source_sha256 for r in chosen.itertuples()}
        if set(previous_hashes) != set(manifest.itertuples(index=False, name=None)):
            raise SystemExit("Daftar foto berubah sejak tuning. Bandingkan lagi tiga ambang pada data ini.")

    if tuning:
        import onnxruntime as ort
        ort.disable_telemetry_events()
        from rembg import new_session, remove
        providers = ["CPUExecutionProvider"]
        if args.device == "gpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        elif args.device == "gpu":
            print("CUDA tidak tersedia. Inferensi memakai CPU.", flush=True)
        session = new_session("u2net", providers=providers)
        if session.inner_session.get_providers() != providers:
            session.inner_session.set_providers(providers)
        active_providers = session.inner_session.get_providers()
        engine = (f"u2net|rembg={version('rembg')}|onnxruntime={ort.__version__}"
                  f"|pillow={version('Pillow')}|{','.join(active_providers)}")
    else:
        # Apply menggunakan salinan persis peta skor tuning, tanpa membuka sesi model.
        engine = config["engine"]
        session = remove = None
    metadata = dict(method=METHOD, model="u2net", engine=engine, thresholds=thresholds, data_root=str(root),
                    n_images=len(items), counts=counts, only_mask=True, alpha_matting=False, post_process_mask=False,
                    comparison_scope="all available photos; no split", thresholds_are_study_defined=True,
                    table4_mask="raw, score >= T", fragment_ratio="(all foreground pixels - largest 8-connected component pixels) / all foreground pixels",
                    final_roi="filled largest external contour by geometric area", ground_truth_available=False,
                    seed=args.seed, complete=False)
    if not tuning:
        metadata["selected_threshold"] = args.selected_threshold
    run_config = tune_config if tuning else selected_config
    save_json(metadata, run_config)
    if tuning:
        save_csv(manifest, out / "manifest_gambar.csv")

    records = []
    report = out / ("metrik_tiga_threshold_per_gambar.csv" if tuning else "metrik_mask_terpilih_semua_data.csv")
    for i, (label, photo) in enumerate(items, 1):
        row = dict(kelas=label, filename=photo.name)
        name = png_name(photo)
        try:
            rgb = load_rgb(photo)
            fingerprint = hashlib.sha256(rgb).hexdigest()
            row.update(height=rgb.shape[0], width=rgb.shape[1], source_sha256=fingerprint)
            if not tuning and previous_hashes[label, photo.name] != fingerprint:
                raise ValueError("Piksel foto berubah sejak tuning, ulangi perbandingan ambang.")
            score = get_score(rgb, out / "cache_alpha_u2net" / label / name, fingerprint, engine, session, remove)
        except Exception as exc:
            print(f"Gagal membaca/memproses {label}/{photo.name}: {exc}", flush=True)
            records.extend(dict(row, threshold=t, status="error", detail=str(exc)) for t in thresholds)
        else:
            for t in thresholds:
                try:
                    raw, final, metrics = analyze(score, t)
                    suffix = Path(f"threshold_{t}") / label / name
                    stage = "tuning" if tuning else "terpilih"
                    save_png(Image.fromarray(raw), out / f"binary_{stage}" / suffix)
                    mask_image = Image.fromarray(final)
                    save_png(mask_image, out / f"mask_{stage}" / suffix)
                    if not tuning:
                        roi = Image.fromarray(rgb)
                        roi.putalpha(mask_image)
                        save_png(roi, out / "roi_rgba_terpilih" / suffix)
                    status = "empty_mask" if metrics["empty_mask"] else "ok"
                    records.append(dict(row, threshold=t, status=status, **metrics))
                except Exception as exc:
                    print(f"Gagal {label}/{photo.name}, T={t}: {exc}", flush=True)
                    records.append(dict(row, threshold=t, status="error", detail=str(exc)))
        if i % 10 == 0 or i == len(items):
            print(f"{i}/{len(items)} foto", flush=True)

    columns = ["kelas", "filename", "threshold", "status", "detail", "height", "width", "source_sha256", *METRICS]
    result = pd.DataFrame(records).reindex(columns=columns)
    save_csv(result, report)
    errors = int((result.status == "error").sum())
    if tuning:
        summary = summarize(result)
        for alias in ("ringkasan_tiga_threshold.csv", "ringkasan_threshold.csv"):
            save_csv(summary, out / alias)
        all_images = summary[summary.kelas == "gabungan"]
        table = pd.DataFrame({
            "threshold": all_images.threshold, "n_images": all_images.n_images, "n_measured": all_images.n_measured,
            "n_empty_roi": all_images.n_empty, "n_fragment_ratio_defined": all_images.n_fragment_ratio_defined,
            "mean_component_count": all_images.mean_n_components,
            "mean_fragment_area_ratio_x1e5": all_images.mean_noise_area_ratio * 1e5,
            "mean_raw_mask_area_percent": all_images.mean_area_ratio * 100,
        })
        save_csv(table, out / "tabel_4_rembg.csv")
        create_panels(result, thresholds, root, out, args)
    metadata.update(complete=errors == 0, n_processing_errors=errors,
                    n_empty_roi=int((result.status == "empty_mask").sum()))
    save_json(metadata, run_config)
    if errors:
        raise SystemExit(f"{errors} kombinasi foto/ambang gagal. Lihat kolom detail di {report} lalu jalankan ulang.")
    print(f"ROI kosong: {metadata['n_empty_roi']} kombinasi foto/ambang.", flush=True)
    if tuning:
        print("Selesai. Bandingkan tabel_4_rembg.csv dan panel_visual/. Ambang akhir dipilih setelah pemeriksaan.", flush=True)
    else:
        print(f"Selesai. Mask dan ROI terpilih tersimpan untuk T={thresholds[0]}.", flush=True)


if __name__ == "__main__":
    main()
