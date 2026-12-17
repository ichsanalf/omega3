# omega3

Dokumentasi urutan pengerjaan dan struktur folder pada repositori.

## Repository Path
```text
https://github.com/ichsanalf/omega3
```

## Path Folder Lokal
```text
C:\Users\ichsan\Downloads\kodingan
```

## Struktur Repositori
```text
omega3/
├── hasil_ekstraksi_fitur/          # Folder hasil ekstraksi 18 fitur
├── hasil_tuning_metode/            # Folder hasil tuning metode
├── README.md                       # Dokumentasi proyek
├── hasil_data_uji.csv              # Output hasil pengujian model
├── hasil_split_telur.csv           # Output hasil pembagian data per telur
├── hasil_tuning_rembg              # Output hasil tuning rembg
├── tuning_otsu_ellipse.py          # 1. Tuning praproses (Otsu Ellipse)
├── tuning_rembg.py                 # 1. Tuning praproses (Rembg)
├── ekstraksi_18_fitur.py           # 2. Ekstraksi 18 fitur
├── split_per_telur.py              # 3. Split data per telur
├── tuning_gridsearch_5fold_telur.py # 4. Tuning GridSearch 5-Fold per telur
└── model_uji.py                    # 5. Pengujian model
```

## Urutan Pengerjaan

1. **Tuning Praproses**
   * `tuning_otsu_ellipse.py` (Otsu Ellipse)
   * `tuning_rembg.py` (Rembg)
2. **Ekstraksi 18 Fitur**
   * `ekstraksi_18_fitur.py`
3. **Split per Telur**
   * `split_per_telur.py`
4. **Tuning GridSearch 5-Fold Telur**
   * `tuning_gridsearch_5fold_telur.py`
5. **Model Uji**
   * `model_uji.py`
