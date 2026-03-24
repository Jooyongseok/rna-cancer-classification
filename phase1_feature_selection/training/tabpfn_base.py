import os
import argparse
import pandas as pd
import numpy as np
import json
import torch
from tabpfn import TabPFNClassifier
import warnings
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

TARGET_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']
SLICE_SIZE = 500

parser = argparse.ArgumentParser()
parser.add_argument('--feature_dir', type=str, required=True)
parser.add_argument('--save_dir', type=str, required=True)
parser.add_argument('--max_models', type=int, default=5)
args = parser.parse_args()

FEATURE_DIR = args.feature_dir
SAVE_DIR = args.save_dir
MAX_MODELS = args.max_models
os.makedirs(SAVE_DIR, exist_ok=True)

MODEL_CONFIG = {
    'model': 'TabPFNClassifier',
    'n_estimators': 32,
    'device': 'cuda', # <--- 일단 설정은 cuda
    'slice_size': SLICE_SIZE,
    'max_models': MAX_MODELS
}

def check_active_device():
    """ 실제 TabPFN이 사용할 디바이스 확인 """
    req_device = MODEL_CONFIG['device']
    
    print("\n🔍 [Execution Mode Check]")
    if req_device == 'cuda' and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"   👉 PROCESSOR : [GPU] Active 🚀")
        print(f"   👉 Device    : {gpu_name}")
    else:
        print(f"   👉 PROCESSOR : [CPU] Only 🐢")
        if req_device == 'cuda':
            print("   ⚠️ Warning   : CUDA requested but not available!")
    print("="*60 + "\n")

def save_config():
    path = f"{SAVE_DIR}/params.json"
    with open(path, 'w') as f:
        json.dump(MODEL_CONFIG, f, indent=4)

def get_data(ds):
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

def run():
    print(f"🚀 [Step 2] Training Start")
    check_active_device() # <--- 여기서 팩트 체크!
    save_config()
    
    for ds in TARGET_DATASETS:
        print(f"   📂 {ds}: ", end="", flush=True)
        feat_file = f"{FEATURE_DIR}/{ds}_ranked.csv"
        
        if not os.path.exists(feat_file):
            print("No features.")
            continue
            
        ranked = pd.read_csv(feat_file)['Feature'].tolist()
        try: X_tr, y_tr, X_te, y_te = get_data(ds)
        except: continue
            
        for i in range(MAX_MODELS):
            m_name = f"M{i+1}"
            save_path = f"{SAVE_DIR}/{ds}_{m_name}.npz"
            
            if os.path.exists(save_path):
                continue
            
            s, e = i*SLICE_SIZE, (i+1)*SLICE_SIZE
            if s >= len(ranked): break
            
            sel = ranked[s:e]
            model = TabPFNClassifier(device=MODEL_CONFIG['device'], n_estimators=32)
            model.fit(X_tr[sel], y_tr)
            
            np.savez_compressed(save_path, 
                train_prob=model.predict_proba(X_tr[sel]), 
                test_prob=model.predict_proba(X_te[sel]),
                y_train=y_tr, y_test=y_te)
            print(f"{m_name} ", end="", flush=True)
        print("Done/Checked.")

if __name__ == "__main__":
    run()