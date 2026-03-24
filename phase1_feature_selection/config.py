# config.py
"""
[Project Configuration]
- 모든 경로와 실험 파라미터를 한곳에서 관리합니다.
- 작업 디렉토리: /data2/project/2025winter/jys0207/rna
"""
import os
from pathlib import Path

class Config:
    # ==========================================
    # 1. Path Settings (서버 환경)
    # ==========================================
    # 현재 작업 디렉토리
    WORK_DIR = Path("/data2/project/2025winter/jys0207/rna")
    
    # 원본 데이터가 있는 경로 (읽기 전용)
    DATA_SOURCE_DIR = Path("/data2/project/ahnbi/geneexp2/data")
    
    # 결과 저장 경로 (자동 생성)
    RESULT_DIR = WORK_DIR / "results"
    LOG_DIR = WORK_DIR / "logs"

    # ==========================================
    # 2. Target Datasets (Sample >= 400)
    # ==========================================
    DATASETS = [
        "BLCA", "BRCA", "COADREAD", "GEA", "HNSC", 
        "KIRCKICH", "LGGGBM", "LUAD", "LUSC", "SKCM", 
        "THCA", "UCEC"
    ]
    
    # 파일명 규칙 (Dataset 이름 뒤에 붙는 접미사)
    FILE_SUFFIX_DATA = "_v12_20210228.tsv"
    FILE_SUFFIX_CV = "_CVfolds_5FOLD_v12_20210228.tsv"

    # ==========================================
    # 3. Experiment 1 Settings
    # ==========================================
    SEED = 42
    N_FOLDS = 5
    
    # Feature Selection 관련
    FEATURE_TAG = "GEXP"      # 유전자 발현 피쳐 태그
    N_SELECTED = 500          # 선택할 피쳐 개수
    
    # 실험 1 반복 횟수 (Random Selection)
    N_RANDOM_REPEATS = 10

    @staticmethod
    def makedirs():
        """결과 및 로그 디렉토리 생성"""
        Config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
        Config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Config] Directories ready: {Config.RESULT_DIR}")

    @staticmethod
    def get_data_path(dataset: str) -> Path:
        return Config.DATA_SOURCE_DIR / f"{dataset}{Config.FILE_SUFFIX_DATA}"

    @staticmethod
    def get_cv_path(dataset: str) -> Path:
        return Config.DATA_SOURCE_DIR / f"{dataset}{Config.FILE_SUFFIX_CV}"

if __name__ == "__main__":
    Config.makedirs()
    print(f"Target Datasets: {len(Config.DATASETS)}")