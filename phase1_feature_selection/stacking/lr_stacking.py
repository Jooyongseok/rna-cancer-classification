import os
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, 
    f1_score, precision_score, recall_score,
    roc_auc_score, matthews_corrcoef, log_loss, cohen_kappa_score
)
import warnings

warnings.filterwarnings('ignore')
TARGET_DATASETS = ['BLCA', 'LUAD', 'LGGGBM', 'HNSC', 'LUSC']

parser = argparse.ArgumentParser()
parser.add_argument('--proba_dir', type=str, required=True)
parser.add_argument('--save_csv_path', type=str, required=True)
parser.add_argument('--max_models', type=int, default=5)
args = parser.parse_args()

PROBA_DIR = args.proba_dir
CSV_PATH = args.save_csv_path
MAX_MODELS = args.max_models

def load_npz(path):
    """ Train/Test 확률값과 정답 모두 로드 (Stacking 학습용) """
    d = np.load(path)
    k = list(d.keys())
    
    tr = d['train_prob'] if 'train_prob' in k else d['train']
    te = d['test_prob'] if 'test_prob' in k else d['test']
    
    yt = d['y_train'] if 'y_train' in k else None
    ye = d['y_test'] if 'y_test' in k else None
    
    return tr, te, yt, ye

def calculate_detailed_metrics(y_true, y_pred, y_prob):
    metrics = {}
    metrics['ACC'] = accuracy_score(y_true, y_pred)
    metrics['BACC'] = balanced_accuracy_score(y_true, y_pred)
    metrics['F1_W'] = f1_score(y_true, y_pred, average='weighted')
    metrics['Prec_W'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['Rec_W'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    metrics['F1_Mac'] = f1_score(y_true, y_pred, average='macro')
    metrics['Prec_Mac'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['Rec_Mac'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['MCC'] = matthews_corrcoef(y_true, y_pred)
    metrics['Kappa'] = cohen_kappa_score(y_true, y_pred)
    try:
        if y_prob.shape[1] > 1:
            metrics['AUC_OVR'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
            metrics['LogLoss'] = log_loss(y_true, y_prob)
        else:
            metrics['AUC_OVR'] = 0.0; metrics['LogLoss'] = 0.0
    except:
        metrics['AUC_OVR'] = 0.0; metrics['LogLoss'] = 0.0
    return metrics

def run():
    print(f"🚀 [Step 3] Evaluation (Logistic Stacking)")
    
    all_results = []
    
    for ds in TARGET_DATASETS:
        print(f"\n📂 [Processing]: {ds}")
        
        loaded_models = []
        y_tr_global = None
        y_te_global = None
        
        # 데이터 로드
        for i in range(MAX_MODELS):
            m_name = f"M{i+1}"
            path = f"{PROBA_DIR}/{ds}_{m_name}.npz"
            
            if os.path.exists(path):
                try:
                    tr, te, yt, ye = load_npz(path)
                    loaded_models.append((m_name, tr, te)) # Train Prob도 저장
                    
                    if y_tr_global is None: 
                        y_tr_global = yt
                        y_te_global = ye
                except: pass
        
        if not loaded_models:
            print("   ❌ No models found.")
            continue

        # -------------------------------------------------------
        # 누적 스태킹 루프
        # -------------------------------------------------------
        current_tr_list = []
        current_te_list = []
        combo_names = []
        
        for m_name, tr_p, te_p in loaded_models:
            
            # [A] Single Model (개별 성능)
            pred_s = np.argmax(te_p, axis=1)
            scores_s = calculate_detailed_metrics(y_te_global, pred_s, te_p)
            
            row_s = {
                'Dataset': ds, 
                'Mode': 'Single', 
                'Count': 1, 
                'Combination': m_name
            }
            row_s.update(scores_s)
            all_results.append(row_s)
            
            # [B] Cumulative Stacking (누적 로지스틱 앙상블)
            current_tr_list.append(tr_p)
            current_te_list.append(te_p)
            combo_names.append(m_name)
            
            current_combo_str = "+".join(combo_names)
            
            # 1. 메타 데이터 생성 (확률값 옆으로 붙이기)
            X_meta_tr = np.hstack(current_tr_list)
            X_meta_te = np.hstack(current_te_list)
            
            # 2. 로지스틱 회귀 학습 (메타 모델)
            meta_model = LogisticRegression(random_state=42, n_jobs=-1, max_iter=1000)
            meta_model.fit(X_meta_tr, y_tr_global)
            
            # 3. 최종 예측
            pred_stack = meta_model.predict(X_meta_te)
            prob_stack = meta_model.predict_proba(X_meta_te)
            
            scores_stack = calculate_detailed_metrics(y_te_global, pred_stack, prob_stack)
            
            row_stack = {
                'Dataset': ds, 
                'Mode': 'Stacking', # <--- 구분자 변경
                'Count': len(combo_names), 
                'Combination': current_combo_str
            }
            row_stack.update(scores_stack)
            all_results.append(row_stack)
            
            print(f"   🔸 [{m_name}] BACC: {scores_s['BACC']:.3f} -> 🔹 [Stacking] BACC: {scores_stack['BACC']:.3f}")

    if all_results:
        df = pd.DataFrame(all_results)
        
        # 컬럼 순서 정리
        p_cols = ['Dataset', 'Mode', 'Count', 'Combination', 'BACC', 'F1_W', 'AUC_OVR']
        other = [c for c in df.columns if c not in p_cols]
        df = df[p_cols + other]
        
        print("\n" + "="*80)
        print("📊 Summary (Single vs Logistic Stacking)")
        print(df[['Dataset', 'Mode', 'Combination', 'BACC', 'F1_W']])
        print("="*80)
        
        df.to_csv(CSV_PATH, index=False)
        print(f"📝 Full Metrics saved to: {CSV_PATH}")
    else:
        print("❌ No results.")

if __name__ == "__main__":
    run()