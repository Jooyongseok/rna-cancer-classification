import os
import argparse
import pandas as pd
import numpy as np
import json
import torch
from tabpfn import TabPFNClassifier
import warnings
from sklearn.preprocessing import LabelEncoder
import math
import multiprocessing
import time
import datetime
import sys # 추가됨

warnings.filterwarnings('ignore')

# 기본 데이터셋
DEFAULT_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']
SLICE_SIZE = 500

parser = argparse.ArgumentParser()
parser.add_argument('--feature_dir', type=str, required=True)
parser.add_argument('--save_dir', type=str, required=True)
parser.add_argument('--max_models', type=int, default=5) 
parser.add_argument('--target_datasets', type=str, nargs='+', default=None) 
args = parser.parse_args()

FEATURE_DIR = args.feature_dir
SAVE_DIR = args.save_dir
TARGET_DATASETS = args.target_datasets if args.target_datasets else DEFAULT_DATASETS

os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_CONFIG = {
    'model': 'TabPFNClassifier',
    'slice_size': SLICE_SIZE,
    'strategy': 'ALL_FEATURES_PARALLEL_INSTANT_LOG'
}

def save_config():
    path = f"{SAVE_DIR}/params.json"
    with open(path, 'w') as f:
        json.dump(MODEL_CONFIG, f, indent=4)

def get_data(ds):
    try:
        from data_loader import DataLoader
        loader = DataLoader(ds)
        X, y, cv_df = loader.load_data()
        m_tr = cv_df["R1:F1"] == 0
        m_te = cv_df["R1:F1"] == 1
        X_tr, y_tr = X[m_tr], y[m_tr]
        X_te, y_te = X[m_te], y[m_te]
        le = LabelEncoder()
        y_tr = le.fit_transform(y_tr)
        y_te = le.transform(y_te)
        return X_tr, y_tr, X_te, y_te
    except Exception as e:
        print(f"❌ Error loading {ds}: {e}", flush=True)
        return None, None, None, None

def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))

def worker_process(gpu_id, task_queue):
    device_str = f"cuda:{gpu_id}"
    # flush=True 추가: 즉시 출력
    print(f"   🔧 [Worker Started] GPU {gpu_id} ready.", flush=True)
    
    while True:
        try:
            ds = task_queue.get_nowait()
        except multiprocessing.queues.Empty:
            break
            
        print(f"   ▶️  [{device_str}] Start Dataset: {ds}", flush=True)
        
        feat_file = f"{FEATURE_DIR}/{ds}_ranked.csv"
        if not os.path.exists(feat_file):
            print(f"   ⚠️ [{device_str}] No feature file for {ds}", flush=True)
            continue
            
        ranked = pd.read_csv(feat_file)['Feature'].tolist()
        total_feats = len(ranked)
        required_models = math.ceil(total_feats / SLICE_SIZE)
        
        X_tr, y_tr, X_te, y_te = get_data(ds)
        if X_tr is None: continue
        
        print(f"      [{device_str}] {ds}: Target {required_models} models ({total_feats} feats)", flush=True)
        
        ds_start_time = time.time()
        
        for i in range(required_models):
            iter_start = time.time()
            m_name = f"M{i+1}"
            save_path = f"{SAVE_DIR}/{ds}_{m_name}.npz"
            
            # 이미 있으면 스킵
            if os.path.exists(save_path):
                # 스킵하더라도 로그는 찍어줌 (진행상황 파악용)
                if (i+1) % 5 == 0: 
                    print(f"      [{device_str}] {ds} | Skipped {m_name} (Exists)", flush=True)
                continue
            
            s, e = i*SLICE_SIZE, (i+1)*SLICE_SIZE
            if s >= total_feats: break
            
            sel = ranked[s:e]
            
            model = TabPFNClassifier(device=device_str, n_estimators=32)
            model.fit(X_tr[sel], y_tr)
            
            np.savez_compressed(save_path, 
                train_prob=model.predict_proba(X_tr[sel]), 
                test_prob=model.predict_proba(X_te[sel]),
                y_train=y_tr, y_test=y_te)
            
            # --- [스마트 진행률 표시] ---
            progress = (i + 1) / required_models
            percent = progress * 100
            
            elapsed_total = time.time() - ds_start_time
            avg_time_per_model = elapsed_total / (i + 1)
            remaining_models = required_models - (i + 1)
            eta_str = format_time(remaining_models * avg_time_per_model)
            
            bar_len = 15
            filled_len = int(bar_len * progress)
            bar = '█' * filled_len + '-' * (bar_len - filled_len)
            
            # ★ 핵심: 조건문 없이 매번 출력 + flush=True ★
            print(f"      [{device_str}] {ds} |{bar}| {percent:5.1f}% "
                  f"({i+1}/{required_models}) ⏳ ETA: {eta_str}", flush=True)
                
        print(f"   ✅ [{device_str}] Finished {ds} (Total: {format_time(time.time() - ds_start_time)})", flush=True)

    print(f"   👋 [Worker Finished] GPU {gpu_id} done.", flush=True)

def run():
    # 표준 출력 버퍼링 끄기 (Python 레벨)
    sys.stdout.reconfigure(line_buffering=True)
    
    print(f"🚀 [Step 2] Training Start (Instant Log Mode)", flush=True)
    save_config()
    
    task_queue = multiprocessing.Queue()
    for ds in TARGET_DATASETS:
        task_queue.put(ds)
        
    processes = []
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    for gpu_id in range(num_gpus):
        p = multiprocessing.Process(target=worker_process, args=(gpu_id, task_queue))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("\n✅ All training tasks completed.", flush=True)

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    run()