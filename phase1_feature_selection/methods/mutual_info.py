import os
import argparse
import pandas as pd
import numpy as np
import json
import time
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder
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
# ⚙️ [설정] Mutual Information
# =================================================================
MI_PARAMS = {
    'n_neighbors': 3,       # 이웃 수 (데이터가 적으면 3~5가 적당)
    'random_state': 42,
    'discrete_features': False # 유전자 발현량은 연속형 데이터임
}

def save_config():
    path = f"{SAVE_DIR}/params.json"
    config = MI_PARAMS.copy()
    config['method'] = 'Mutual Information (MI) Score'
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
        
        # 라벨 인코딩 (문자열 -> 숫자)
        le = LabelEncoder()
        y_tr = le.fit_transform(y_tr)
        
        return X_tr, y_tr
    except Exception as e:
        print(f"❌ Error loading {ds}: {e}")
        return None, None

def run():
    print(f"🚀 [Step 1] Feature Selection (Mutual Information)")
    save_config()
    
    for ds in TARGET_DATASETS:
        print(f"\n📂 Processing: {ds} ...")
        start_time = time.time()
        
        X_tr, y_tr = get_data(ds)
        if X_tr is None: continue
        
        print(f"   Shape: {X_tr.shape} | Calculating MI Scores...")
        
        # 🔥 Mutual Information 계산
        # (유전자 개수가 많으면 시간이 좀 걸릴 수 있음)
        mi_scores = mutual_info_classif(X_tr, y_tr, **MI_PARAMS)
        
        # 랭킹 매기기 (점수 높은 순)
        rank_idx = np.argsort(mi_scores)[::-1]
        
        # 결과 저장
        final_path = f"{SAVE_DIR}/{ds}_ranked.csv"
        
        # 상위 5개 미리보기
        top_feats = X_tr.columns[rank_idx]
        top_scores = mi_scores[rank_idx]
        
        pd.DataFrame({
            'Feature': top_feats, 
            'Importance': top_scores
        }).to_csv(final_path, index=False)
        
        elapsed = time.time() - start_time
        print(f"   ✅ Done! (Elapsed: {elapsed:.2f}s)")
        print(f"      Top 1: {top_feats[0]} (Score: {top_scores[0]:.4f})")
        print(f"      Last : {top_feats[-1]} (Score: {top_scores[-1]:.4f})")
        
        # 만약 Last 점수가 0에 가깝다면 성공적인 것임
        if top_scores[-1] < 0.001:
            print("      ✨ Tail scores are zero (Good Separation!)")
        else:
            print("      ⚠️ Tail scores are still high (Data contains high redundancy)")

if __name__ == "__main__":
    run()