import os
import argparse
import pandas as pd
import numpy as np
import json
import socket
import multiprocessing
import time
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings

warnings.filterwarnings('ignore')

# 처리할 데이터셋 목록
TARGET_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir', type=str, required=True)
args = parser.parse_args()

SAVE_DIR = args.save_dir
os.makedirs(SAVE_DIR, exist_ok=True)

# =================================================================
# ⚙️ [설정] PLS-DA
# =================================================================
PLS_PARAMS = {
    'n_components': 20,         # 상위 20개 차원(Latent Variable)만 사용 (충분함)
    'scale': False              # 아래에서 수동으로 스케일링 함
}

def save_config():
    path = f"{SAVE_DIR}/params.json"
    config = PLS_PARAMS.copy()
    config['method'] = 'PLS-DA Weight Selection'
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
        
        # 원-핫 인코딩 (PLS는 y가 행렬이어야 성능이 좋음)
        y_tr_onehot = pd.get_dummies(y_tr)
        
        # 스케일링 (차원 축소에서 필수!)
        scaler = StandardScaler()
        X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr), columns=X_tr.columns)
        
        return X_tr_scaled, y_tr_onehot
    except Exception as e:
        print(f"❌ Error loading {ds}: {e}")
        return None, None

def run():
    print(f"🚀 [Step 1] Feature Selection (PLS-DA Based)")
    save_config()
    
    for ds in TARGET_DATASETS:
        print(f"\n📂 Processing: {ds} ...")
        start_time = time.time()
        
        X_tr, y_tr = get_data(ds)
        if X_tr is None: continue
        
        print(f"   Shape: {X_tr.shape} | Running PLS-DA (n={PLS_PARAMS['n_components']})...")
        
        # 1. PLS 모델 학습
        pls = PLSRegression(**PLS_PARAMS)
        pls.fit(X_tr, y_tr)
        
        # 2. 중요도 추출 (가중치 벡터의 크기 계산)
        # x_weights_: (n_features, n_components)
        # 각 피쳐가 20개의 차원을 만드는 데 얼마나 기여했는지 제곱합으로 계산
        
        # 절대값 평균보다는 제곱합(Magnitude)이 더 정확함
        importances = np.sum(np.square(pls.x_weights_), axis=1)
        
        # 정규화 (0~1) - 보기에 좋게
        importances = importances / np.max(importances)
        
        # 3. 랭킹 매기기
        rank_idx = np.argsort(importances)[::-1] # 내림차순
        
        final_path = f"{SAVE_DIR}/{ds}_ranked.csv"
        
        pd.DataFrame({
            'Feature': X_tr.columns[rank_idx], 
            'Importance': importances[rank_idx]
        }).to_csv(final_path, index=False)
        
        elapsed = time.time() - start_time
        print(f"   ✅ Done! (Elapsed: {elapsed:.2f}s)")
        print(f"      Top Feature: {X_tr.columns[rank_idx][0]} ({importances[rank_idx][0]:.4f})")

if __name__ == "__main__":
    run()