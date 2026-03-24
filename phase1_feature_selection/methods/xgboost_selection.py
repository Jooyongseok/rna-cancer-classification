import os
import argparse
import pandas as pd
import numpy as np
import xgboost as xgb
import json
import platform, socket, multiprocessing
import torch
from sklearn.preprocessing import LabelEncoder
import warnings
import time

warnings.filterwarnings('ignore')

# 처리할 데이터셋 목록
TARGET_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir', type=str, required=True)
args = parser.parse_args()

SAVE_DIR = args.save_dir
os.makedirs(SAVE_DIR, exist_ok=True)

# =================================================================
# 🔥 [XGBoost High-Performance Parameters]
# 'gpu_id' 삭제 -> 'device'로 통합 (예: 'cuda:0')
# =================================================================
BASE_XGB_PARAMS = {
    'n_estimators': 2000,        
    'learning_rate': 0.01,       
    'max_depth': 8,              
    'subsample': 0.7,            
    'colsample_bytree': 0.6,     
    'gamma': 0.2,                
    'reg_alpha': 1.0,            
    'reg_lambda': 1.5,           
    
    # ★ 수정됨: device는 Worker에서 'cuda:0' 등으로 설정됨
    # 'tree_method': 'gpu_hist', (자동 설정됨)
    'n_jobs': -1,
    'random_state': 42,
    'use_label_encoder': False,
    'eval_metric': 'mlogloss'
}

def print_system_info():
    print("="*60)
    print(f"📅 Date       : {pd.Timestamp.now()}")
    print(f"💻 Hostname   : {socket.gethostname()}")
    print(f"🧠 CPU Cores  : {multiprocessing.cpu_count()}")
    if torch.cuda.is_available():
        cnt = torch.cuda.device_count()
        print(f"🚀 GPU Avail  : Yes ({cnt} devices found)")
        print(f"   👉 Strategy : Parallel Processing on {cnt} GPUs ⚔️")
    print("="*60)

def save_config():
    path = f"{SAVE_DIR}/params.json"
    with open(path, 'w') as f:
        params_to_save = BASE_XGB_PARAMS.copy()
        params_to_save['device'] = "Dynamic (cuda:0 or cuda:1)"
        json.dump(params_to_save, f, indent=4)

def get_data(ds):
    """ 데이터 로드 함수 """
    try:
        from data_loader import DataLoader
        loader = DataLoader(ds)
        X, y, cv_df = loader.load_data()
        mask = cv_df["R1:F1"] == 0
        X_tr, y_tr = X[mask], y[mask]
        le = LabelEncoder()
        y_tr = le.fit_transform(y_tr)
        return X_tr, y_tr
    except Exception as e:
        print(f"❌ Error loading {ds}: {e}")
        return None, None

def worker_process(gpu_id, task_queue):
    """
    GPU ID를 받아서 device string을 생성 (예: cuda:0)
    """
    # ★ 핵심 수정: gpu_id 대신 device 문자열 사용
    device_str = f"cuda:{gpu_id}"
    print(f"   🔧 [Worker Started] targeting {device_str}")
    
    while True:
        try:
            ds = task_queue.get_nowait()
        except multiprocessing.queues.Empty:
            break
            
        print(f"   ▶️  [{device_str}] Processing: {ds} ...")
        start_time = time.time()
        
        # 1. 데이터 로드
        X_tr, y_tr = get_data(ds)
        if X_tr is None:
            print(f"   ⚠️ [{device_str}] Skipped {ds} (Load Failed)")
            continue
            
        # 2. 파라미터 설정 (device 할당)
        current_params = BASE_XGB_PARAMS.copy()
        current_params['device'] = device_str  # <--- 여기가 바뀜
        
        # 3. XGBoost 학습
        try:
            model = xgb.XGBClassifier(**current_params)
            model.fit(X_tr, y_tr)
            
            # 4. 중요도 저장
            imps = model.feature_importances_
            idx = np.argsort(imps)[::-1]
            
            path = f"{SAVE_DIR}/{ds}_ranked.csv"
            pd.DataFrame({'Feature': X_tr.columns[idx], 'Importance': imps[idx]}).to_csv(path, index=False)
            
            elapsed = time.time() - start_time
            print(f"   ✅ [{device_str}] Done: {ds} ({elapsed:.1f}s)")
            
        except Exception as e:
            print(f"   ❌ [{device_str}] Failed {ds}: {e}")

    print(f"   👋 [Worker Finished] {device_str} going to sleep.")

def run():
    print_system_info()
    print(f"🚀 [Step 1] XGBoost Feature Selection (Dual-GPU Parallel)")
    save_config()
    
    # 2. 작업 큐 생성
    task_queue = multiprocessing.Queue()
    for ds in TARGET_DATASETS:
        task_queue.put(ds)
        
    # 3. 프로세스 생성
    processes = []
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    
    for gpu_id in range(num_gpus):
        p = multiprocessing.Process(target=worker_process, args=(gpu_id, task_queue))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("\n✅ All datasets processed.")

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    run()
    