#!/usr/bin/env python3
"""Bandingkan tiga filter median untuk Otsu–Ellipse pada data/{biasa,omega}.

Rancangan:
  R (red) channel -> medianBlur(k=3,9,15) -> Otsu binary
  -> largest external contour -> fitEllipse -> final clean mask.
  Jika ellipse tidak bisa dibuat, fallback ke largest filled contour,
  tetapi fallback dicatat eksplisit dan tidak dianggap ellipse-success.

Mode tuning:
    python3 -u tuning_otsu_ellipse.py
Mode apply (SETELAH keputusan berdasarkan hasil numerik + visual):
    python3 -u tuning_otsu_ellipse.py --mode apply --selected-kernel 3

Folder hasil:
  hasil_tuning_otsu_ellipse/ di samping skrip.
  Tidak mengubah gambar asli dan tidak membuat train/validation/test.

Rujukan metodologis:
- Ma et al. (2017), PLOS ONE, doi:10.1371/journal.pone.0190054:
  Gambar 3d–3f dan bagian ROI: median 3x3, lalu Otsu pada kanal R
  untuk menemukan telur bebek pada citra peneropongan. ROI mereka dipotong persegi.
- Otsu (1979), IEEE TSMC, doi:10.1109/TSMC.1979.4310076:
  threshold ditentukan otomatis dari histogram.
- Huang et al. (1979), IEEE TASSP, doi:10.1109/TASSP.1979.1163188:
  median filtering dua dimensi.
- Fitzgibbon et al. (1999), IEEE TPAMI, doi:10.1109/34.765658:
  prinsip fitting elips dari kumpulan titik.
- Duan et al. (2016), doi:10.11975/j.issn.1002-6819.2016.15.039:
  Otsu pada citra yang dikoreksi dengan R-2G, lalu perbandingan elips dari kontur
  langsung dengan elips dari convex hull untuk mengukur bentuk telur.
- Đỗ Hoàng Sơn dan Nguyễn Tấn Tiến (2013), doi:10.15625/1813-9663/29/2/2778:
  fitEllipse dan ellipse untuk mask pada citra peneropongan telur puyuh.
  Peneliti mengalikan ukuran elips dengan 1.05. Skrip ini memakai ukuran hasil fit.

Kernel 3,9,15 adalah DESAIN EKSPERIMEN kita. Rujukan Ma et al. memakai 3x3,
BUKAN rekomendasi ukuran 9x9 atau 15x15.

Tanpa ground truth: ellipse overlap dan metrik mask hanya proksi kualitas,
BUKAN IoU / Dice terhadap anotasi kebenaran.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

LABELS = ("biasa", "omega")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
KERNELS = (3, 9, 15)
METRICS = (
    "otsu_threshold", "raw_area_ratio", "clean_area_ratio", "main_contour_area_ratio",
    "n_contours", "n_other_contours", "noise_area_ratio", "largest_contour_fraction",
    "removed_foreground_ratio", "filled_gap_ratio", "ellipse_success", "fallback_contour",
    "contour_ellipse_overlap_proxy", "ellipse_area_error_proxy", "border_touch", "empty_mask",
    "processing_seconds"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    project = Path(__file__).resolve().parent
    p.add_argument("--data-root", type=Path, default=project/"data")
    p.add_argument("--output", type=Path, default=project/"hasil_tuning_otsu_ellipse")
    p.add_argument("--mode", choices=("tuning", "apply"), default="tuning")
    p.add_argument("--selected-kernel", type=int, choices=KERNELS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--panel-per-class", type=int, default=12)
    p.add_argument("--priority-per-class", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    return p.parse_args()


def collect_images(root: Path):
    rows = []
    for kelas in LABELS:
        folder = root/kelas
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder tidak ada: {folder}")
        files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                       key=lambda x: x.name.lower())
        if not files:
            raise ValueError(f"Tidak ada gambar di {folder}")
        out_names = set()
        for p in files:
            safe = png_name(p)
            if safe in out_names:
                raise ValueError(f"Bentrok nama mask pada kelas {kelas}: {p.name}")
            out_names.add(safe)
            rows.append(dict(kelas=kelas, filename=p.name, input_path=str(p)))
    return rows


def png_name(p: Path):
    return f"{p.stem}__{p.suffix[1:].lower()}.png"


def read_rgb(p: Path):
    with Image.open(p) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8).copy()


def evaluate(rgb: np.ndarray, kernel: int):
    h, w = rgb.shape[:2]
    start = time.perf_counter()
    red = rgb[:,:,0]
    smooth = cv2.medianBlur(red, kernel)
    threshold, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = np.array([cv2.contourArea(c) for c in contours], dtype=float)
    main_area = float(areas.max()) if len(areas) else 0.
    all_area = float(areas.sum()) if len(areas) else 0.
    primary = contours[int(np.argmax(areas))] if main_area > 0 else None
    best_mask = np.zeros((h,w), np.uint8)
    reference_contour_mask = np.zeros((h,w), np.uint8)
    ellipse_success = 0
    fallback = 0
    ellipse_overlap = np.nan
    ellipse_area_error = np.nan
    if primary is not None:
        cv2.drawContours(reference_contour_mask, [primary], -1, 255, cv2.FILLED)
        if len(primary) >= 5:
            try:
                fitted = cv2.fitEllipse(primary)
                cv2.ellipse(best_mask, fitted, 255, thickness=-1)
                if best_mask.any():
                    ellipse_success = 1
                    inter = np.logical_and(best_mask != 0, reference_contour_mask != 0).sum()
                    union = np.logical_or(best_mask != 0, reference_contour_mask != 0).sum()
                    ellipse_overlap = float(inter/union) if union else np.nan
                    axes = fitted[1]
                    ellipse_geo_area = float(math.pi * axes[0] * axes[1] / 4)
                    ellipse_area_error = abs(main_area/ellipse_geo_area - 1) if ellipse_geo_area > 0 else np.nan
            except cv2.error:
                pass
        if not ellipse_success:
            fallback = 1
            best_mask[:] = reference_contour_mask
    raw = binary > 0
    clean = best_mask > 0
    fg = int(raw.sum())
    nonempty = int(clean.any())
    n_pixels = h*w
    met = dict(
        otsu_threshold=float(threshold),
        raw_area_ratio=float(fg/n_pixels),
        clean_area_ratio=float(clean.sum()/n_pixels),
        main_contour_area_ratio=float(main_area/n_pixels),
        n_contours=len(contours),
        n_other_contours=max(0,len(contours)-1),
        noise_area_ratio=float((all_area-main_area)/all_area) if all_area>0 else np.nan,
        largest_contour_fraction=float(main_area/all_area) if all_area>0 else 0.,
        removed_foreground_ratio=float(np.logical_and(raw,~clean).sum()/n_pixels),
        filled_gap_ratio=float(np.logical_and(~raw,clean).sum()/n_pixels),
        ellipse_success=int(ellipse_success),
        fallback_contour=int(fallback),
        contour_ellipse_overlap_proxy=float(ellipse_overlap),
        ellipse_area_error_proxy=float(ellipse_area_error),
        border_touch=int(bool(clean[0].any() or clean[-1].any() or clean[:,0].any() or clean[:,-1].any())),
        empty_mask=int(not nonempty),
        processing_seconds=float(time.perf_counter()-start)
    )
    return met, dict(smooth=smooth, binary=binary, clean_mask=best_mask)


def save_png(path: Path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(path)


def summarize(df):
    data=[]
    for kelas in ('gabungan',)+LABELS:
        subset=df if kelas == 'gabungan' else df[df.kelas == kelas]
        for k in KERNELS:
            chunk=subset[subset.median_kernel == k]
            good=chunk[chunk.status == 'ok']
            row={"kelas":kelas, "median_kernel":k, "n_images":len(chunk),
                 "n_success":len(good), "n_failed":len(chunk)-len(good),
                 "success_rate":100*len(good)/len(chunk) if len(chunk) else np.nan}
            for c in METRICS:
                row['mean_'+c]=float(good[c].mean()) if len(good) else np.nan
                row['median_'+c]=float(good[c].median()) if len(good) else np.nan
            data.append(row)
    return pd.DataFrame(data)


def panel_of(rgb, masks_by_kernel, mets_by_kernel, outfile, label, *, on_photo=False):
    W,H=350,310
    canvas=Image.new('RGB', (W*4, H+35), 'white')
    dr=ImageDraw.Draw(canvas)
    dr.text((10,10), label, fill='black')
    variants=[('ASLI',rgb)]
    for k in KERNELS:
        m=masks_by_kernel[k]
        mask=m['clean_mask'] > 0
        roi=rgb.copy()
        if not on_photo:
            roi[~mask]=255
        cnt,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if cnt:
            color = (0, 220, 255) if on_photo else (235, 45, 45)
            width = max(2, round(max(mask.shape) / 185)) if on_photo else 2
            cv2.drawContours(roi, cnt, -1, color, width)
        met = mets_by_kernel[k]
        boundary = {1: "elips", 0: "kontur"}.get(met.get("ellipse_success"), "mask")
        caption = f'Median {k}x{k} | {boundary} | luas {100 * met["clean_area_ratio"]:.2f}%'
        variants.append((caption,roi))
    for idx,(name,arr) in enumerate(variants):
        im=Image.fromarray(np.asarray(arr,dtype=np.uint8))
        im.thumbnail((W-20,H-55),getattr(Image, 'Resampling', Image).LANCZOS)
        canvas.paste(im,(idx*W+(W-im.width)//2,55+(H-55-im.height)//2))
        dr.text((idx*W+10,36),name,fill=(15,15,15))
    outfile.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(outfile)


def create_panels(rows, df, output, seed, random_per_class, priority_per_class):
    rng=random.Random(seed)
    chosen=[]
    ok=df[df.status=='ok']
    # Biggest difference in final ROI area between candidate kernels.
    wide = (ok.reindex(columns=['kelas', 'filename', 'median_kernel', 'clean_area_ratio'])
            .pivot(index=['kelas', 'filename'], columns='median_kernel', values='clean_area_ratio')
            .reindex(columns=KERNELS).dropna())
    wide['delta_area_ratio']=(wide.max(axis=1)-wide.min(axis=1))
    wide.reset_index()[['kelas','filename','delta_area_ratio']].to_csv(output/'prioritas_perubahan_area.csv',index=False)
    for kelas in LABELS:
        candidates=[r for r in rows if r['kelas']==kelas and (kelas,r['filename']) in wide.index]
        random_sel=rng.sample(candidates,min(random_per_class,len(candidates)))
        sorted_sel=(wide.reset_index().query('kelas == @kelas')
                    .sort_values('delta_area_ratio',ascending=False)['filename'].head(priority_per_class).tolist())
        for r in random_sel:
            chosen.append((kelas,r['filename'],'acak'))
        seen={x[1] for x in chosen if x[0]==kelas}
        for fn in sorted_sel:
            if fn not in seen:
                chosen.append((kelas,fn,'sensitif_kernel'))
                seen.add(fn)
    panel_meta=[]
    rubric=[]
    for i,(kelas,fn,reason) in enumerate(chosen,1):
        orig=Path(next(r['input_path'] for r in rows if r['kelas']==kelas and r['filename']==fn))
        try:
            rgb=read_rgb(orig)
            masks={}
            metrics={}
            for k in KERNELS:
                mfile=output/'mask_tuning'/f'median_{k}'/kelas/png_name(orig)
                with Image.open(mfile) as im:
                    mask=np.asarray(im.convert('L'),dtype=np.uint8)
                masks[k]={'clean_mask':mask}
                v=ok[(ok.kelas==kelas)&(ok.filename==fn)&(ok.median_kernel==k)]
                metrics[k] = v.iloc[0][['clean_area_ratio', 'ellipse_success']].to_dict()
                rubric.append(dict(kelas=kelas,filename=fn,median_kernel=k,reason=reason,
                                  cakupan_telur_0_2='',latar_terbuang_0_2='',batas_bentuk_0_2='',catatan=''))
            panel_of(rgb,masks,metrics,output/'panel_visual'/kelas/png_name(orig),f'{kelas}/{fn}')
            panel_of(rgb, masks, metrics, output/'panel_garis_asli'/kelas/png_name(orig),
                     f'{kelas}/{fn} | batas mask pada foto asli', on_photo=True)
            panel_meta.append(dict(kelas=kelas,filename=fn,reason=reason))
        except Exception as exc:
            print('GAGAL PANEL',kelas,fn,exc,flush=True)
    pd.DataFrame(panel_meta, columns=['kelas', 'filename', 'reason']).to_csv(
        output/'manifest_panel_visual.csv', index=False)
    pd.DataFrame(rubric, columns=['kelas', 'filename', 'median_kernel', 'reason',
                                  'cakupan_telur_0_2', 'latar_terbuang_0_2', 'batas_bentuk_0_2',
                                  'catatan']).to_csv(output/'penilaian_visual_template.csv', index=False)


def main():
    a=parse_args()
    cv2.setNumThreads(a.threads)
    root=Path(a.data_root).expanduser().resolve()
    out=Path(a.output).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    items=collect_images(root)
    pd.DataFrame(items).to_csv(out/'manifest_gambar.csv',index=False)
    print('Gambar:',len(items),'per kelas:',{k:sum(x['kelas']==k for x in items) for k in LABELS},flush=True)
    if a.mode=='apply':
        if a.selected_kernel is None:
            raise ValueError('Apply memerlukan --selected-kernel 3, 9, atau 15.')
        if not (out/'ringkasan_tiga_kernel.csv').is_file():
            raise FileNotFoundError('Lakukan tuning dahulu; ringkasan_tiga_kernel.csv tidak ditemukan.')
        kernels=[a.selected_kernel]
    else:
        kernels=list(KERNELS)
    records=[]
    for i,item in enumerate(items,1):
        orig=Path(item['input_path'])
        try:
            rgb=read_rgb(orig)
            for k in kernels:
                start=time.perf_counter()
                met,imgs=evaluate(rgb,k)
                base=(out/'mask_tuning'/f'median_{k}' if a.mode=='tuning'
                      else out/'mask_terpilih'/f'median_{k}')
                save_png(base/item['kelas']/png_name(orig),imgs['clean_mask'])
                if a.mode=='apply':
                    save_png(out/'binary_terpilih'/f'median_{k}'/item['kelas']/png_name(orig),imgs['binary'])
                    # RGBA preserves original colors for plotting; alpha mask can be read separately.
                    rgba=np.dstack([rgb,imgs['clean_mask']])
                    save_png(out/'roi_rgba_terpilih'/f'median_{k}'/item['kelas']/png_name(orig),rgba)
                records.append(dict(kelas=item['kelas'],filename=item['filename'],median_kernel=k,
                                    status='ok' if met['empty_mask']==0 else 'empty_mask',**met))
        except Exception as exc:
            print('ERROR',item['kelas'],item['filename'],exc,flush=True)
            for k in kernels:
                if not any(x['kelas']==item['kelas'] and x['filename']==item['filename'] and x['median_kernel']==k for x in records):
                    records.append(dict(kelas=item['kelas'],filename=item['filename'],median_kernel=k,status=f'error: {exc}'))
        if i%10==0 or i==len(items):
            print(f'Processed {i}/{len(items)}',flush=True)
    d=pd.DataFrame(records)
    if a.mode=='apply':
        d.to_csv(out/'metrik_mask_terpilih_semua_data.csv',index=False)
        (out/'konfigurasi_terpilih.json').write_text(json.dumps(dict(
            model='median R+Otsu+largest external contour+ellipse',selected_median_kernel=a.selected_kernel,
            dataset=str(root),n_images=len(items),no_ground_truth=True,
            references=['Ma et al. (2017) 10.1371/journal.pone.0190054','Otsu (1979) 10.1109/TSMC.1979.4310076',
                        'Fitzgibbon et al. (1999) 10.1109/34.765658',
                        'Duan et al. (2016) 10.11975/j.issn.1002-6819.2016.15.039',
                        'Đỗ and Nguyễn (2013) 10.15625/1813-9663/29/2/2778']
        ),indent=2),encoding='utf-8')
        print('SELESAI APPLY:',out/'mask_terpilih',out/'roi_rgba_terpilih',flush=True)
        return
    d.to_csv(out/'metrik_tiga_kernel_per_gambar.csv',index=False)
    summarize(d).to_csv(out/'ringkasan_tiga_kernel.csv',index=False)
    create_panels(items,d,out,a.seed,a.panel_per_class,a.priority_per_class)
    (out/'konfigurasi_tuning.json').write_text(json.dumps(dict(
        model='median R+Otsu+largest external contour+ellipse',kernels=list(KERNELS),
        dataset=str(root),n_images=len(items),ground_truth=False,no_split=True,
        channel='R',otsu_threshold='one global threshold per filtered image',
        methods=['median blur','Otsu threshold','largest contour','cv2.fitEllipse'],
        research_design_kernel_sizes=True,
        references=['Ma et al. (2017) 10.1371/journal.pone.0190054',
                    'Huang et al. (1979) 10.1109/TASSP.1979.1163188',
                    'Otsu (1979) 10.1109/TSMC.1979.4310076',
                    'Fitzgibbon et al. (1999) 10.1109/34.765658',
                    'Duan et al. (2016) 10.11975/j.issn.1002-6819.2016.15.039',
                    'Đỗ and Nguyễn (2013) 10.15625/1813-9663/29/2/2778']
    ),indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'PETUNJUK.txt').write_text(
        'Lihat ringkasan_tiga_kernel.csv dan panel_visual/ untuk membandingkan 3x3, 9x9, 15x15.\n'
        'Panel panel_garis_asli/ menampilkan batas mask akhir pada foto asli yang sama.\n'
        'Label elips dan kontur menunjukkan bagaimana mask akhir dibuat.\n'
        'Tanpa ground truth, jangan menyebut metrik proxy sebagai accuracy atau IoU segmentasi.\n'
        'Periksa keberhasilan ellipse, noise area ratio, jumlah kontur, luas ROI,\n'
        'contour-vs-ellipse overlap (proxy internal) dan apakah batas telur utuh secara visual.\n'
        'Setelah memilih kernel, jalankan python3 tuning_otsu_ellipse.py --mode apply --selected-kernel K dengan K bernilai 3, 9, atau 15.\n',
        encoding='utf-8')
    print('SELESAI TUNING. Ringkasan:',out/'ringkasan_tiga_kernel.csv',flush=True)
    print('Panel:',out/'panel_visual',flush=True)
    print('Batas pada foto asli:',out/'panel_garis_asli',flush=True)

if __name__=='__main__':
    main()



