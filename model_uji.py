#!/usr/bin/env python3
"""Verifikasi prediksi TEST menggunakan enam model .joblib hasil tuning G5.

Jalankan di ~/revisi_18nov:
    python3 -u verifikasi_model_tersimpan_g5.py

Script ini TIDAK melakukan Grid Search, TIDAK melatih ulang, dan TIDAK mengubah
model/parameter. Gunakan hanya untuk model .joblib yang Anda sendiri buat dan
percayai, karena memuat joblib menjalankan proses deserialisasi Python.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def performance(y,p,s):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p),precision_macro=precision_score(y,p,average='macro',zero_division=0),
                recall_macro=recall_score(y,p,average='macro',zero_division=0),f1_macro=f1_score(y,p,average='macro',zero_division=0),
                roc_auc=roc_auc_score(y,s),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def run(root):
    out=root/'hasil_verifikasi_test_g5';out.mkdir(exist_ok=True)
    tuned=root/'hasil_tuning_gridsearch_5fold'
    parsed=json.loads((tuned/'run_manifest.json').read_text())
    best=json.loads((tuned/'best_hyperparameters.json').read_text())
    mapping_file=root/'split_per_telur'/'pemetaan_foto_telur.csv'
    paths=[mapping_file]+[root/'hasil_ekstraksi_18_fitur'/f'fitur_18_{x}.csv' for x in ['otsu_ellipse','rembg']]
    for file in paths:
        expected=parsed['sha256_sources'].get(file.name)
        if expected != sha256(file):raise RuntimeError('Input data berbeda dari tuning sebelumnya: '+str(file))
    mapping=read_csv(mapping_file)
    dev=[r for r in mapping if r['bagian']=='pengembangan']
    test=[r for r in mapping if r['bagian']=='uji']
    assert len(dev)==540 and len(test)==60
    assert len(set(r['id_telur'] for r in dev))==180 and len(set(r['id_telur'] for r in test))==20
    assert not(set(r['id_telur'] for r in dev)&set(r['id_telur'] for r in test))
    assert Counter((r['kelas'] for r in test))=={'biasa':30,'omega':30}
    labels={'biasa':0,'omega':1}
    y=np.array([labels[r['kelas']] for r in test]); all_rows=[];pred_rows=[]
    selected=best['selected_method']+'_'+best['selected_model']
    for method in ['otsu_ellipse','rembg']:
        all_features=read_csv(root/'hasil_ekstraksi_18_fitur'/f'fitur_18_{method}.csv')
        values={(r['kelas'],r['filename']):r for r in all_features}
        assert len(values)==600 and len(all_features)==600
        X=np.asarray([[float(values[(r['kelas'],r['filename'])][col]) for col in parsed['features']] for r in test],dtype=float)
        assert X.shape==(60,18) and np.isfinite(X).all()
        for model in ['svm','rf','xgboost']:
            tag=f'{method}_{model}'
            filename=tuned/f'model_{tag}.joblib'
            # Buka hanya model trusted yang dibuat sendiri di G5.
            clf=joblib.load(filename)
            p=clf.predict(X).astype(int)
            s=clf.decision_function(X) if model=='svm' else clf.predict_proba(X)[:,1]
            s=np.asarray(s).ravel()
            m=performance(y,p,s)
            all_rows.append(dict(metode=method,model=model,utama_dari_cv=int(tag==selected),
                                 jumlah_foto=60,prediksi_benar=int(sum(p==y)),**m))
            for i,r in enumerate(test):
                pred_rows.append(dict(metode=method,model=model,kelas=r['kelas'],id_telur=r['id_telur'],
                                      filename=r['filename'],posisi_foto=r['posisi_foto'],aktual=int(y[i]),
                                      prediksi=int(p[i]),score_omega=float(s[i]),benar=int(p[i]==y[i])))
            print(f'{tag}: {int(sum(p==y))}/60 = {m["accuracy"]*100:.2f}%, F1-macro={m["f1_macro"]:.4f}, AUC={m["roc_auc"]:.4f}',flush=True)
    write_csv(out/'ringkasan_test_g5.csv',all_rows)
    write_csv(out/'prediksi_test_g5.csv',pred_rows)
    print('Model utama tetap:',selected,'(ditentukan dari CV, bukan dari TEST)')
    print('Hasil tersimpan di:',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    run(args.project_root.expanduser().resolve())
