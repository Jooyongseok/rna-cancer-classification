import os
import argparse
import pandas as pd
import numpy as np
import json
import socket
import multiprocessing
import time
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
import warnings
import joblib

warnings.filterwarnings('ignore')

# 처리할 데이터셋 목록
TARGET_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir', type=str, required=True)
args = parser.parse_args()

SAVE_DIR = args.save_dir
os.makedirs(SAVE_DIR, exist_ok=True)

# 스냅샷 저장용 폴더
SNAPSHOT_DIR = os.path.join(SAVE_DIR, "snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# =================================================================
# ⚙️ [설정] 로지스틱 회귀 & Permutation Importance
# =================================================================
LR_PARAMS = {
    'penalty': 'l1',            # L1 규제 (불필요한 변수 제거 효과)
    'C': 0.5,                   # 규제 강도 (작을수록 규제 강함)
    'solver': 'liblinear',      # L1 규제에 적합한 솔버
    'max_iter': 2000,
    'random_state': 42,
    'n_jobs': 1                 # LR 자체는 단일 코어 (Permutation에서 병렬 처리함)
}

PERMUTATION_REPEATS = 50        # 총 반복 횟수
SNAPSHOT_INTERVAL = 5           # 저장 주기 (5번마다)

def print_system_info():
    print("="*60)
    print(f"📅 Date       : {pd.Timestamp.now()}")
    print(f"💻 Hostname   : {socket.gethostname()}")
    print(f"🧠 CPU Cores  : {multiprocessing.cpu_count()}")
    print("="*60)

def save_config():
    path = f"{SAVE_DIR}/params.json"
    config = LR_PARAMS.copy()
    config['permutation_repeats'] = PERMUTATION_REPEATS
    with open(path, 'w') as f:
        json.dump(config, f, indent=4)

def get_data(ds):
    try:
        from data_loader import DataLoader
        loader = DataLoader(ds)
        X, y, cv_df = loader.load_data()
        
        # 학습 데이터만 사용 (R1:F1 == 0)
        mask = cv_df["R1:F1"] == 0
        X_tr, y_tr = X[mask], y[mask]
        
        # 라벨 인코딩
        le = LabelEncoder()
        y_tr = le.fit_transform(y_tr)
        
        # 스케일링 (로지스틱 회귀는 스케일링 필수!)
        scaler = StandardScaler()
        X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns)
        
        return X_tr_scaled, y_tr
    except Exception as e:
        print(f"❌ Error loading {ds}: {e}")
        return None, None

def run():
    print_system_info()
    print(f"🚀 [Step 1] Feature Selection (Logistic Regression + Permutation 50x)")
    save_config()
    
    for ds in TARGET_DATASETS:
        print(f"\n📂 Processing: {ds} ...")
        X_tr, y_tr = get_data(ds)
        
        if X_tr is None:
            continue
            
        print(f"   Shape: {X_tr.shape} | Training LR Base Model...")
        
        # 1. 기본 모델 학습
        model = LogisticRegression(**LR_PARAMS)
        model.fit(X_tr, y_tr)
        
        print(f"   ✅ Base Model Trained. Starting Permutation Importance ({PERMUTATION_REPEATS} repeats)...")
        
        # 2. 순열 중요도 계산 (직접 루프를 돌며 스냅샷 저장)
        # sklearn의 permutation_importance는 한 번에 결과를 뱉으므로, 
        # 스냅샷 기능을 위해 5회씩 끊어서 실행하거나, 직접 구현해야 함.
        # 여기서는 joblib 병렬 처리를 활용해 직접 구현에 가깝게 처리.
        
        total_importances = np.zeros(X_tr.shape[1])
        start_time = time.time()
        
        # 5번씩 끊어서 실행 (배치 처리)
        n_batches = PERMUTATION_REPEATS // SNAPSHOT_INTERVAL
        
        for batch in range(n_batches):
            current_repeats = SNAPSHOT_INTERVAL
            current_iter = (batch + 1) * SNAPSHOT_INTERVAL
            
            # 병렬로 순열 중요도 계산 (n_jobs=-1 : 모든 코어 사용)
            result = permutation_importance(
                model, X_tr, y_tr, 
                n_repeats=current_repeats, 
                random_state=42 + batch, 
                n_jobs=-1,
                scoring='neg_log_loss' # 또는 'neg_log_loss'
            )
            
            # 중요도 누적 (평균 * 횟수)
            batch_sum = result.importances_mean * current_repeats
            total_importances += batch_sum
            
            # 현재까지의 평균
            current_mean = total_importances / current_iter
            
            # --- 스냅샷 저장 ---
            idx = np.argsort(current_mean)[::-1] # 내림차순 정렬
            snap_path = f"{SNAPSHOT_DIR}/{ds}_iter{current_iter}.csv"
            
            pd.DataFrame({
                'Feature': X_tr.columns[idx], 
                'Importance': current_mean[idx]
            }).to_csv(snap_path, index=False)
            
            elapsed = time.time() - start_time
            print(f"      📸 Snapshot saved: iter {current_iter}/{PERMUTATION_REPEATS} "
                  f"(Elapsed: {elapsed:.1f}s)")
            
        # 3. 최종 결과 저장
        final_idx = np.argsort(current_mean)[::-1]
        final_path = f"{SAVE_DIR}/{ds}_ranked.csv"
        
        pd.DataFrame({
            'Feature': X_tr.columns[final_idx], 
            'Importance': current_mean[final_idx]
        }).to_csv(final_path, index=False)
        
        print(f"   ✅ Done! Saved final ranking to: {final_path}")

if __name__ == "__main__":
    run()