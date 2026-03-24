# -*- coding: utf-8 -*-
"""
config.py

[Project Configuration]
- 모든 경로와 실험 파라미터를 한곳에서 관리합니다.
"""
from pathlib import Path

class Config:
    # ==========================================
    # 1. Path Settings (jys0207 환경에 맞게 수정됨)
    # ==========================================
    # (수정) 본인의 실제 작업 디렉토리로 변경
    WORK_DIR = Path("/project/ahnailab/jys0207/rna2/03_05")

    # (유지) 원본 데이터 경로는 기존과 동일하게 유지 (읽기 전용)
    DATA_SOURCE_DIR = Path("/project/ahnailab/data/geneexp2")

    # 결과/로그 저장 경로 (WORK_DIR 하위에 생성되므로 권한 문제가 없음)
    RESULT_DIR = WORK_DIR / "final_results"
    LOG_DIR = WORK_DIR / "final_logs"
    ARTIFACT_DIR = WORK_DIR / "artifacts" # 필요시 추가

    # ==========================================
    # 2. Data file name rules
    # ==========================================
    FILE_SUFFIX_DATA = "_v12_20210228.tsv"
    FILE_SUFFIX_CV = "_CVfolds_5FOLD_v12_20210228.tsv"

    # ==========================================
    # 3. Experiment Settings
    # ==========================================
    SEED = 42
    N_FOLDS = 5
    FEATURE_TAG = "GEXP"

    @staticmethod
    def makedirs():
        """결과 및 로그 디렉토리 생성"""
        # parents=True를 쓰더라도 WORK_DIR이 권한이 있는 내 폴더이므로 안전함
        Config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
        Config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Config] Directories ready: {Config.RESULT_DIR}, {Config.LOG_DIR}")

    @staticmethod
    def get_data_path(dataset: str) -> Path:
        return Config.DATA_SOURCE_DIR / f"{dataset}{Config.FILE_SUFFIX_DATA}"

    @staticmethod
    def get_cv_path(dataset: str) -> Path:
        return Config.DATA_SOURCE_DIR / f"{dataset}{Config.FILE_SUFFIX_CV}"

if __name__ == "__main__":
    Config.makedirs()