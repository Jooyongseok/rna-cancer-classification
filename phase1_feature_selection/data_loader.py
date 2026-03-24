# data_loader.py
"""
[Data Loader Module] (Updated)
- TSV 파일을 읽어서 GEXP 피쳐(X)와 Labels(y)를 분리합니다.
- CV Fold 정보도 함께 로드하며, 샘플 ID 정렬(Alignment)을 수행합니다.
"""
import pandas as pd
import numpy as np
from config import Config

class DataLoader:
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.data_path = Config.get_data_path(dataset_name)
        self.cv_path = Config.get_cv_path(dataset_name)

    def load_data(self):
        """
        데이터와 CV 파일을 로드하고 X, y, cv로 분리합니다.
        
        Returns:
            X (pd.DataFrame): GEXP Features (Samples x Features)
            y (pd.Series): Target Labels (Samples,)
            cv_indices (pd.DataFrame): 5-Fold Indices
        """
        
        print(f"[{self.dataset_name}] Loading raw data...")
        
        # 1. 데이터 파일 로드
        try:
            df = pd.read_csv(self.data_path, sep='\t', index_col=0)
        except FileNotFoundError:
            print(f"[Error] File not found: {self.data_path}")
            return None, None, None

        # 2. 타겟 변수 (Labels) 분리
        # 데이터셋마다 타겟 컬럼명이 'Labels' 또는 'Label'일 수 있어 확인
        if 'Labels' in df.columns:
            target_col = 'Labels'
        elif 'Label' in df.columns:
            target_col = 'Label'
        else:
            # 타겟 컬럼을 못 찾으면 에러 발생시키지 않고 첫번째 non-GEXP 컬럼을 의심해봄
            non_gexp = [c for c in df.columns if Config.FEATURE_TAG not in c]
            target_col = non_gexp[0]
            print(f"[Warning] 'Labels' column not found. Using '{target_col}' as target.")

        y = df[target_col].copy()
        
        # 3. GEXP 피쳐 (X) 분리
        # Config에 정의된 태그(GEXP)가 포함된 컬럼만 선택
        feature_cols = [c for c in df.columns if Config.FEATURE_TAG in c]
        X = df[feature_cols].copy()
        
        # 4. CV Fold 파일 로드
        try:
            cv_df = pd.read_csv(self.cv_path, sep='\t', index_col=0)
        except FileNotFoundError:
            print(f"[Error] CV File not found: {self.cv_path}")
            return None, None, None

        # 5. 데이터 정렬 (Alignment) - 중요!
        # 데이터 파일과 CV 파일의 샘플 순서가 다를 수 있으므로 CV 파일 기준으로 교집합만 남김
        common_indices = X.index.intersection(cv_df.index)
        
        if len(common_indices) != len(X):
            print(f"[Info] Aligning samples: {len(X)} -> {len(common_indices)} (Common with CV)")
        
        X = X.loc[common_indices]
        y = y.loc[common_indices]
        cv_df = cv_df.loc[common_indices]

        # 6. 정보 출력
        print(f"[{self.dataset_name}] Ready.")
        print(f"   - Samples: {X.shape[0]}")
        print(f"   - Features: {X.shape[1]} (Tag: '{Config.FEATURE_TAG}')")
        print(f"   - Classes: {y.nunique()} {y.unique()}")
        
        return X, y, cv_df

# ==========================================
# 테스트 실행 코드 (검증용)
# ==========================================
if __name__ == "__main__":
    # BLCA 데이터셋으로 테스트
    loader = DataLoader("LGGGBM")
    X, y, cv = loader.load_data()
    
    if X is not None:
        print("\n[Verification]")
        print("X head (Features):")
        print(X.columns)

        print(X.iloc[:3, :3]) # 앞부분 3행 3열만 출력
        print("\ny head (Labels):")
        print(y.head(3))
        print("\nCV head:")
        print(cv.head(3))
        