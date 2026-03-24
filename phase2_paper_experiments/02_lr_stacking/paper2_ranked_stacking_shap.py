# -*- coding: utf-8 -*-
"""
paper2_ranked_stacking_shap_top100_lr400_withshap.py

목적
- TabPFN SHAP(내장/확장)으로 LR ranked csv의 상위 shap_rank_topn 피처(기본: 전체)에 대해 블록별 SHAP을 계산하고 global 중요도 랭킹을 만든 뒤,
  그 중 상위 top100을 fixed_top으로 사용한다. (remainder가 있으면 tail 500 블록을 추가하고 중복은 제거)
  이후 LR ranked list(전체)에서 fixed_top을 제외한 tail400을 결합해 500개 블록을 만들고 TabPFN 스태킹을 수행한다.
- 블록별 TabPFN base 확률(OOF + test) 생성 및 캐싱
- k=1..K 스태킹(LogisticRegression) 평가 지표 저장 + ROC npz 저장
- SHAP/블록/스태킹 단계별 시간 및 CPU/GPU 사용량 스냅샷을 CSV로 기록
- 중간 중단 대비: SHAP 블록별, base_npz 블록별, stacking k별 체크포인트 파일을 이용해 재시작 가능

블록 생성 규칙
- fixed_top = SHAP global ranking 상위 top100
- tail_pool = LR ranked list에서 fixed_top 제거 후 남은 리스트
- M_i = fixed_top + tail_pool[(i-1)*400 : i*400]
- tail_pool이 400으로 나누어 떨어지는 만큼만 사용, remainder drop

중요 파라미터
- train/test split: cv_df["R1:F1"] (train=0, test=1) 80/20 고정
- TabPFN n_estimators: 기본 32 (OOM 시 fallback 가능, 로그/결과에 기록)
- 평가: accuracy, precision/recall/f1 weighted, balanced accuracy, AUROC weighted OVR, logloss
- ROC npz 저장: y_true(int), y_proba(float), class_names(list)

의존
- config.py, data_loader.py (프로젝트 기준)
- tabpfn, torch
- (선택) tabpfn_extensions (TabPFN SHAP 구현이 여기 있을 수 있음)
- (선택) psutil, pynvml 또는 nvidia-smi

실행 예시 (nohup)
nohup python paper2_ranked_stacking_shap_top100_lr400_withshap.py \
  --datasets ACC BLCA BRCA CESC COADREAD ESCC GEA HNSC LGGGBM LUAD LUSC UCEC \
  --rank_dir /data2/project/2025summer/jud9679/paper2/artifacts/features/LR \
  --out_dir  /data2/project/2025summer/jud9679/paper2/results2/stacking_shap_top100_lr400 \
  --device cuda:0 --n_estimators 32 \
  > nohup_shap_top100.log 2>&1 &

주의
- TabPFN SHAP 백엔드가 설치되어 있지 않으면 SHAP 단계에서 ImportError가 발생한다.
  이 경우 tabpfn_extensions 설치 여부를 확인해야 한다.
"""

import os
# ---------------------------------------------------------
# Runtime safety defaults (can be overridden by CLI args)
# - Prevent accidental CPU overuse / process explosion on shared servers
# ---------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("BLIS_NUM_THREADS", "4")
# joblib/loky: if used by dependencies, cap CPU count to avoid spawning many workers
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import re
import json
import time
import csv
import argparse
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

from contextlib import nullcontext

try:
    from threadpoolctl import threadpool_limits  # type: ignore
except Exception:
    threadpool_limits = None

try:
    from joblib import parallel_backend  # type: ignore
except Exception:
    parallel_backend = None


def apply_cpu_limits(cpu_threads: int, torch_threads: int, logger: Optional[logging.Logger] = None) -> None:
    """Apply conservative CPU/thread limits for shared servers (per process)."""
    cpu_threads = max(1, int(cpu_threads))
    torch_threads = max(1, int(torch_threads))
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"
    ]:
        os.environ[k] = str(cpu_threads)
    # Cap loky just in case (avoid spawning many python processes)
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

    try:
        torch.set_num_threads(torch_threads)
        torch.set_num_interop_threads(torch_threads)
    except Exception:
        pass

    if logger:
        logger.info(f"[CPU] limits applied: cpu_threads={cpu_threads} torch_threads={torch_threads} loky_max_cpu=1")


def get_threadpool_context(cpu_threads: int):
    """Limit BLAS threadpools (numpy/sklearn) using threadpoolctl if available."""
    if threadpool_limits is None:
        return nullcontext()
    return threadpool_limits(limits=max(1, int(cpu_threads)))


def get_shap_backend_context(shap_threads: int):
    """Force SHAP/joblib parallelism to use threads (not processes)."""
    if parallel_backend is None:
        return nullcontext()
    return parallel_backend("threading", n_jobs=max(1, int(shap_threads)))


import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    log_loss,
)

import torch
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from config import Config
from data_loader import DataLoader


# =========================================================
# Logging
# =========================================================
def build_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# =========================================================
# Utils: feature id mapping (rank csv id -> X column id)
# =========================================================
# - rank csv Feature 예: N:GEXP::FAM92A3:403315:
# - X col     예: N:GEXP::?:403315:
# 둘 다 마지막 ':<digits>:'를 공통 키로 사용해 매핑한다.
_ID_RANK_UNDERSCORE = re.compile(r"_(\d+)_$")   # legacy: N_GEXP__SLC2A7_155184_
_ID_COLON_DIGITS = re.compile(r":(\d+):$")      # common:  N:GEXP::?:155184:


def extract_rank_id(s: str) -> Optional[str]:
    s = str(s)
    m = _ID_COLON_DIGITS.search(s)
    if m:
        return m.group(1)
    m = _ID_RANK_UNDERSCORE.search(s)
    return m.group(1) if m else None


def extract_xcol_id(s: str) -> Optional[str]:
    s = str(s)
    m = _ID_COLON_DIGITS.search(s)
    return m.group(1) if m else None


def build_id_to_xcol_map(x_cols: List[str]) -> Tuple[Dict[str, str], Dict[str, int]]:
    id_to_col: Dict[str, str] = {}
    dup: Dict[str, int] = {}
    for c in x_cols:
        cid = extract_xcol_id(c)
        if cid is None:
            continue
        if cid not in id_to_col:
            id_to_col[cid] = c
        else:
            dup[cid] = dup.get(cid, 1) + 1
    return id_to_col, dup


def map_rank_features_to_xcols(rank_feats: List[str], x_cols: List[str], logger: logging.Logger) -> List[str]:
    # fast exact-match first (rare but safe)
    x_set = set(x_cols)

    id_to_col, dup = build_id_to_xcol_map(x_cols)
    if len(dup) > 0:
        logger.info(f"[FeatureMap] duplicated ids in X: {len(dup)} (kept first only)")

    mapped: List[str] = []
    missing = 0
    seen = set()

    for rf in rank_feats:
        rf = str(rf)

        # 1) exact match
        if rf in x_set:
            col = rf
        else:
            # 2) map by numeric id
            rid = extract_rank_id(rf)
            if rid is None:
                missing += 1
                continue
            col = id_to_col.get(rid)
            if col is None:
                missing += 1
                continue

        if col in seen:
            continue
        seen.add(col)
        mapped.append(col)

    logger.info(f"[FeatureMap] missing dropped: {missing} / {len(rank_feats)}")
    logger.info(f"[FeatureMap] mapped kept: {len(mapped)}")
    return mapped


# =========================================================
# Train/test split by fixed column
# =========================================================
def split_train_test_by_cv(
    X: pd.DataFrame,
    y: pd.Series,
    cv_df: pd.DataFrame,
    split_col: str,
    logger: logging.Logger,
):
    if split_col not in cv_df.columns:
        raise KeyError(f"split_col not found in cv_df: {split_col}. available={list(cv_df.columns)[:10]}...")

    mask_train = (cv_df[split_col].values == 0)
    mask_test = (cv_df[split_col].values == 1)

    X_train = X.loc[mask_train]
    X_test = X.loc[mask_test]
    y_train = y.loc[mask_train]
    y_test = y.loc[mask_test]

    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError("Empty train or test split. Check cv split column values (expect 0/1).")

    logger.info(f"train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test


# =========================================================
# System resource snapshots (CPU/GPU)
# =========================================================
def _safe_import_psutil():
    try:
        import psutil  # type: ignore
        return psutil
    except Exception:
        return None


def _parse_nvidia_smi_csv_line(line: str) -> Dict[str, float]:
    # expected: "util.gpu, util.mem, mem.used, mem.total"
    parts = [p.strip() for p in line.split(",")]
    out = {}
    if len(parts) >= 4:
        try:
            out["gpu_util_pct"] = float(parts[0])
            out["gpu_mem_util_pct"] = float(parts[1])
            out["gpu_mem_used_mb"] = float(parts[2])
            out["gpu_mem_total_mb"] = float(parts[3])
        except Exception:
            pass
    return out


def get_gpu_snapshot(gpu_index: int = 0) -> Dict[str, Any]:
    """
    GPU 스냅샷을 가능한 범위에서 수집한다.
    우선순위: pynvml -> nvidia-smi -> 빈 dict
    """
    # 1) pynvml
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        out = {
            "gpu_util_pct": float(util.gpu),
            "gpu_mem_util_pct": float(util.memory),
            "gpu_mem_used_mb": float(mem.used) / (1024 * 1024),
            "gpu_mem_total_mb": float(mem.total) / (1024 * 1024),
        }
        return out
    except Exception:
        pass

    # 2) nvidia-smi
    try:
        cmd = [
            "nvidia-smi",
            f"--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
            "--format=csv,noheader,nounits",
            "-i",
            str(int(gpu_index)),
        ]
        res = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8").strip()
        if res:
            return _parse_nvidia_smi_csv_line(res.splitlines()[0])
    except Exception:
        pass

    return {}


def get_cpu_snapshot() -> Dict[str, Any]:
    psutil = _safe_import_psutil()
    if psutil is None:
        return {}

    try:
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        out = {
            "cpu_percent": float(psutil.cpu_percent(interval=None)),
            "rss_mb": float(mem.rss) / (1024 * 1024),
            "vms_mb": float(mem.vms) / (1024 * 1024),
        }
        return out
    except Exception:
        return {}


class ResourceCSVLogger:
    """
    stage별 CPU/GPU 스냅샷을 CSV로 누적 기록한다.
    - 재시작 시에도 append 모드로 이어서 기록한다.
    """
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_done = self.csv_path.exists()
        self._fieldnames = [
            "ts",
            "dataset",
            "stage",
            "block",
            "fold",
            "k",
            "cpu_percent",
            "rss_mb",
            "vms_mb",
            "gpu_util_pct",
            "gpu_mem_util_pct",
            "gpu_mem_used_mb",
            "gpu_mem_total_mb",
            "note",
        ]
        if not self._init_done:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._fieldnames)
                w.writeheader()
            self._init_done = True

    def log(
        self,
        dataset: str,
        stage: str,
        block: Optional[int] = None,
        fold: Optional[int] = None,
        k: Optional[int] = None,
        gpu_index: int = 0,
        note: str = "",
    ):
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "dataset": dataset,
            "stage": stage,
            "block": "" if block is None else int(block),
            "fold": "" if fold is None else int(fold),
            "k": "" if k is None else int(k),
            "note": note,
        }
        row.update(get_cpu_snapshot())
        row.update(get_gpu_snapshot(gpu_index=gpu_index))

        # 누락 key 보정
        for k2 in self._fieldnames:
            if k2 not in row:
                row[k2] = ""

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            w.writerow(row)


# =========================================================
# TabPFN safe wrapper + proba alignment
# =========================================================
def make_tabpfn(device: str, n_estimators: int, seed: int):
    """
    TabPFN을 v2로 고정해서 생성한다.
    (v2.5는 gated 모델이라 HF 인증 없으면 다운로드 실패 가능)
    """
    try:
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            device=device,
            n_estimators=n_estimators,
            random_state=seed,
        )
    except TypeError:
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
        try:
            clf.set_params(device=device, n_estimators=n_estimators, random_state=seed)
        except Exception:
            pass
        return clf


def safe_fit_tabpfn(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
    oom_fallback: bool = True,
):
    """
    요구사항: n_estimators=32를 기본으로 시도하되, OOM이면 fallback 가능(로그로 남김).
    """
    tries = [(device, n_estimators)]
    if oom_fallback:
        # 단계적으로 낮추되, 최종적으로 CPU 소형으로라도 진행 가능하게 한다.
        for ne in [16, 8, 4]:
            if n_estimators > ne:
                tries.append((device, ne))
        if device.startswith("cuda"):
            tries.append(("cpu", min(n_estimators, 4)))

    last_err = None
    for dev, ne in tries:
        try:
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            clf = make_tabpfn(dev, ne, seed)
            clf.fit(Xtr, ytr)
            return clf, (dev, ne)
        except torch.OutOfMemoryError as e:
            last_err = e
            logger.warning(f"[TabPFN] OOM on {dev} n_estimators={ne}. retry...")
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        except Exception as e:
            last_err = e
            logger.warning(f"[TabPFN] failed on {dev} n_estimators={ne}: {e}")
            continue

    raise RuntimeError(f"TabPFN fit failed after retries. last_err={last_err}")


def predict_proba_aligned(clf, Xte: np.ndarray, n_classes: int):
    proba = clf.predict_proba(Xte).astype(np.float32)
    classes = getattr(clf, "classes_", None)
    if classes is None:
        return proba

    classes = np.array(classes, dtype=np.int64)
    if proba.shape[1] == n_classes and len(classes) == n_classes:
        return proba

    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    for j, c in enumerate(classes.tolist()):
        if 0 <= int(c) < n_classes:
            out[:, int(c)] = proba[:, j]
    return out


def _sync_cuda_if_needed(device: str):
    """
    GPU 타이밍 측정을 위해 cuda 동기화를 수행한다.
    """
    if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_single_sample_latency_ms(
    clf,
    X_one: np.ndarray,
    n_classes: int,
    device: str,
    warmup: int = 2,
    repeats: int = 10,
) -> float:
    """
    단일 샘플 1회 predict_proba 호출의 평균 지연(ms)을 측정한다.
    - SHAP/Ranking 시간과 무관 (추론 단계만)
    - GPU 사용 시 synchronize로 측정 오차를 줄인다.
    """
    if X_one.ndim != 2 or X_one.shape[0] != 1:
        raise ValueError(f"X_one must be shape (1, n_features). got={X_one.shape}")

    # warmup
    for _ in range(max(0, int(warmup))):
        _sync_cuda_if_needed(device)
        _ = predict_proba_aligned(clf, X_one, n_classes=n_classes)
        _sync_cuda_if_needed(device)

    # timed
    _sync_cuda_if_needed(device)
    t0 = time.perf_counter()
    for _ in range(max(1, int(repeats))):
        _ = predict_proba_aligned(clf, X_one, n_classes=n_classes)
    _sync_cuda_if_needed(device)
    dt = time.perf_counter() - t0
    return float(dt * 1000.0 / max(1, int(repeats)))



def safe_fit_predict_proba_aligned(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    n_classes: int,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
    oom_fallback: bool = True,
    measure_latency: bool = False,
    latency_warmup: int = 2,
    latency_repeats: int = 10,
):
    """
    TabPFN을 fit 한 뒤 predict_proba를 수행한다.
    - n_classes 기준으로 proba 컬럼을 정렬/패딩하여 반환한다.
    - 옵션으로 단일 샘플 추론 지연(ms)도 측정한다.

    Returns:
        proba_full: (n_samples, n_classes)
        used: (device_used, n_estimators_used)
        latency_ms: float or None
    """
    clf, used = safe_fit_tabpfn(
        Xtr=Xtr,
        ytr=ytr,
        device=device,
        n_estimators=n_estimators,
        seed=seed,
        logger=logger,
        oom_fallback=oom_fallback,
    )

    latency_ms = None
    if bool(measure_latency) and Xte.shape[0] > 0:
        try:
            X_one = Xte[:1].astype(np.float32, copy=False)
            latency_ms = measure_single_sample_latency_ms(
                clf=clf,
                X_one=X_one,
                n_classes=n_classes,
                device=used[0],
                warmup=latency_warmup,
                repeats=latency_repeats,
            )
        except Exception as e:
            logger.warning(f"[Latency] measure failed: {e}")
            latency_ms = None

    proba_full = predict_proba_aligned(clf, Xte, n_classes=n_classes)
    return proba_full, used, latency_ms


# =========================================================
# TabPFN SHAP backend resolution

# =========================================================
def resolve_tabpfn_shap_getter(logger: logging.Logger):
    """
    TabPFN SHAP 구현을 여러 경로에서 찾아서 get_shap_values callable을 반환한다.
    반환된 함수 시그니처는 (estimator, test_x, attribute_names=None, **kwargs)를 가정한다.
    """
    # 1) tabpfn_extensions.interpretability.shap.get_shap_values
    try:
        from tabpfn_extensions import interpretability  # type: ignore
        if hasattr(interpretability, "shap") and hasattr(interpretability.shap, "get_shap_values"):
            logger.info("[SHAP] backend: tabpfn_extensions.interpretability.shap.get_shap_values")
            return interpretability.shap.get_shap_values
    except Exception:
        pass

    # 2) direct import
    try:
        from tabpfn_extensions.interpretability.shap import get_shap_values  # type: ignore
        logger.info("[SHAP] backend: tabpfn_extensions.interpretability.shap.get_shap_values (direct)")
        return get_shap_values
    except Exception:
        pass

    raise ImportError(
        "TabPFN SHAP backend not found. "
        "tabpfn_extensions가 설치되어 있는지 확인하세요."
    )


def _reduce_shap_to_importance(shap_vals: Any, n_samples: int, n_features: int) -> np.ndarray:
    """
    shap output을 (n_features,) global importance로 축약한다.

    허용 입력
    - np.ndarray: (n_samples, n_features) 또는 (n_samples, n_features, n_classes)
    - shap.Explanation: .values에 ndarray가 있음
    - list/tuple: 클래스별 list 형태 (각 원소가 ndarray 또는 Explanation)
    """

    def _to_np(v: Any) -> np.ndarray:
        if hasattr(v, "values"):  # shap.Explanation
            v = v.values
        return np.asarray(v)

    sv = shap_vals

    if isinstance(sv, (list, tuple)):
        arrs = [_to_np(x) for x in sv]
        if len(arrs) > 0 and all(a.ndim == 2 for a in arrs):
            sv = np.stack(arrs, axis=2)  # (n_samples, n_features, n_classes)
        else:
            sv = np.asarray(arrs)
    else:
        sv = _to_np(sv)

    if sv.ndim == 2:
        imp = np.mean(np.abs(sv), axis=0)
    elif sv.ndim == 3:
        if sv.shape[0] != n_samples and sv.shape[1] == n_samples and sv.shape[2] == n_features:
            sv = np.transpose(sv, (1, 2, 0))
        imp = np.mean(np.abs(sv), axis=(0, 2))
    else:
        raise ValueError(f"Unexpected SHAP shape: {sv.shape} (ndim={sv.ndim})")

    if imp.shape[0] != n_features:
        raise ValueError(f"SHAP importance size mismatch: {imp.shape[0]} != n_features={n_features}")

    return imp.astype(np.float64, copy=False)

def _min_max_evals_for_permutation(n_features: int) -> int:
    """PermutationExplainer 제약: max_evals >= 2 * n_features + 1"""
    return int(2 * int(n_features) + 1)


def _fallback_perm_shap_values(
    clf: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    max_evals: int,
    logger: logging.Logger,
    shap_threads: int = 1,
) -> Any:
    """
    tabpfn_extensions SHAP 백엔드가 max_evals 전달을 지원하지 않거나 무시할 때의 폴백.
    shap permutation을 직접 호출해서 values를 반환한다.

    반환 형태는 shap.Explanation(.values) 또는 ndarray 계열일 수 있다.
    """
    import shap

    X_background = np.asarray(X_background, dtype=np.float32)
    X_explain = np.asarray(X_explain, dtype=np.float32)

    def model_fn(X):
        X = np.asarray(X, dtype=np.float32)
        return clf.predict_proba(X)

    masker = shap.maskers.Independent(X_background)
    explainer = shap.Explainer(model_fn, masker, algorithm="permutation")

    with get_shap_backend_context(shap_threads):
        exp = explainer(X_explain, max_evals=int(max_evals))

    return exp

def stratified_subsample_indices(y_int: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    """
    y_int에서 클래스 비율을 유지하며 최대 max_n개까지 샘플링한다.
    """
    n = len(y_int)
    if max_n <= 0 or max_n >= n:
        return np.arange(n, dtype=np.int64)

    rng = np.random.RandomState(seed)
    idx_all = np.arange(n, dtype=np.int64)

    # 클래스별 목표 개수
    classes, counts = np.unique(y_int, return_counts=True)
    frac = max_n / float(n)
    target = {int(c): max(1, int(round(cnt * frac))) for c, cnt in zip(classes, counts)}

    picked = []
    for c in classes.tolist():
        c = int(c)
        cand = idx_all[y_int == c]
        rng.shuffle(cand)
        picked.append(cand[: min(len(cand), target[c])])

    picked = np.concatenate(picked) if len(picked) > 0 else idx_all[:max_n]
    if len(picked) > max_n:
        rng.shuffle(picked)
        picked = picked[:max_n]
    return picked.astype(np.int64)


# =========================================================
# SHAP: compute global ranking (with per-block checkpoints)
# =========================================================
# =========================================================
# SHAP: compute global ranking (with per-block checkpoints)
# =========================================================
def compute_shap_global_ranking(
    dataset: str,
    X_train: pd.DataFrame,
    y_train_int: np.ndarray,
    lr_ranked_feats: List[str],
    out_dir: Path,
    shap_block_size: int,
    shap_rank_topn: int,
    shap_fit_max_samples: int,
    shap_test_max_samples: int,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
    reslog: ResourceCSVLogger,
    gpu_index: int,
    expect_total_features: int,
    strict_feature_count: bool,
    force: bool,
    shap_threads: int,
) -> Path:
    """
    1) SHAP 대상 피처 목록을 lr_ranked_feats[:shap_rank_topn] 로 만든다.
    2) disjoint blocks (shap_block_size) 로 쪼개되, 나머지(remainder)가 있으면
       마지막 `tail block`을 추가한다: shap_feats[-shap_block_size:].
       - 이 tail block은 마지막 full block과 겹칠 수 있다.
       - global 랭킹 생성 시 중복 피처는 *앞에서 나온 값*을 유지하고, 뒤에서 나온(보통 tail block) 중복은 버린다.
    3) 블록별 TabPFN fit + SHAP values -> per-feature importance 저장
    4) 모든 블록이 끝나면 global_shap_rank.csv 생성 (Feature, ShapImportance, Block, rank_pos, Rank)
    """
    out_dir = Path(out_dir)

    # 1번(allblocks)과 경로 구조를 맞춘다.
    global_dir = out_dir / "shap_global" / dataset
    global_dir.mkdir(parents=True, exist_ok=True)
    global_csv = global_dir / "global_shap_rank.csv"

    if global_csv.exists() and not force:
        logger.info(f"[SHAP] global cache exists: {global_csv} (skip)")
        return global_csv

    if int(shap_rank_topn) <= 0:
        raise ValueError(f"[SHAP] shap_rank_topn must be positive. got={shap_rank_topn}")

    shap_rank_topn = min(int(shap_rank_topn), len(lr_ranked_feats))
    shap_feats = lr_ranked_feats[:shap_rank_topn]

    if strict_feature_count and expect_total_features > 0 and len(lr_ranked_feats) != int(expect_total_features):
        raise RuntimeError(
            f"[SHAP] feature count mismatch: mapped_lr_ranked={len(lr_ranked_feats)} != expect_total_features={expect_total_features}"
        )

    # 2) block split (+ optional tail block)
    bs = int(shap_block_size)
    if bs <= 0:
        raise ValueError(f"[SHAP] shap_block_size must be positive. got={bs}")

    n_full = len(shap_feats) // bs
    used_n = n_full * bs
    remainder = len(shap_feats) - used_n

    blocks: List[List[str]] = [shap_feats[i * bs:(i + 1) * bs] for i in range(n_full)]

    # tail block: last bs features (overlaps with last full block when remainder>0)
    add_tail_block = (remainder > 0) and (len(shap_feats) >= bs)
    if add_tail_block:
        tail_block = shap_feats[-bs:]
        blocks.append(tail_block)

        prev_set = set()
        for b in blocks[:-1]:
            prev_set.update(b)
        overlap_n = len(prev_set.intersection(tail_block))
        new_n = len(set(tail_block) - prev_set)

        logger.info(
            f"[SHAP] blocks(disjoint)={n_full} used={used_n} remainder={remainder}; "
            f"add tail block size={len(tail_block)} overlap={overlap_n} new={new_n}"
        )
    else:
        if remainder > 0:
            logger.info(f"[SHAP] remainder features without tail-block merge: remainder={remainder} (will be ignored)")
        logger.info(f"[SHAP] blocks(disjoint)={n_full} used={used_n} remainder={remainder}")

    # cache dirs (1번과 동일 네이밍)
    shap_block_dir = out_dir / "shap_blocks" / dataset
    shap_block_dir.mkdir(parents=True, exist_ok=True)

    # backend resolve once
    get_shap_values = resolve_tabpfn_shap_getter(logger)

    block_summ_rows = []

    for bi, feats in enumerate(blocks, start=1):
        imp_csv = shap_block_dir / f"M{bi:03d}_importance.csv"
        meta_json = shap_block_dir / f"M{bi:03d}_meta.json"

        if imp_csv.exists() and meta_json.exists() and not force:
            logger.info(f"[SHAP] block cached: {dataset} M{bi:03d} (skip)")
            continue

        logger.info(f"[SHAP] start {dataset} M{bi:03d} feats={len(feats)}")
        reslog.log(dataset=dataset, stage="shap_block_start", block=bi, gpu_index=gpu_index)

        t0 = time.time()

        # fit/test set (stratified subsample)
        fit_idx = stratified_subsample_indices(y_train_int, max_n=shap_fit_max_samples, seed=seed + bi * 17)
        test_idx = stratified_subsample_indices(y_train_int, max_n=shap_test_max_samples, seed=seed + bi * 19)

        X_fit = X_train[feats].values[fit_idx].astype(np.float32)
        y_fit = y_train_int[fit_idx].astype(np.int64)
        X_test_s = X_train[feats].values[test_idx].astype(np.float32)

        # fit model
        clf, used = safe_fit_tabpfn(
            Xtr=X_fit,
            ytr=y_fit,
            device=device,
            n_estimators=n_estimators,
            seed=seed + bi,
            logger=logger,
            oom_fallback=True,
        )
        used_device, used_ne = used
        if (used_device != device) or (used_ne != n_estimators):
            logger.warning(f"[SHAP] fallback used for {dataset} M{bi:03d}: device={used_device} n_estimators={used_ne}")

        # shap values
        need_max_evals = _min_max_evals_for_permutation(len(feats))

        with get_shap_backend_context(shap_threads):
            try:
                shap_vals = get_shap_values(
                    clf,
                    X_test_s,
                    attribute_names=list(feats),
                    max_evals=need_max_evals,
                )
            except TypeError:
                try:
                    shap_vals = get_shap_values(clf, X_test_s, max_evals=need_max_evals)
                except TypeError:
                    shap_vals = get_shap_values(clf, X_test_s)
            except ValueError as e:
                msg = str(e)
                if ("max_evals" in msg) and ("Permutation" in msg or "Permutation explainer" in msg):
                    logger.warning(
                        f"[SHAP] backend max_evals too low. fallback to direct permutation. "
                        f"need_max_evals={need_max_evals} feats={len(feats)}"
                    )
                    shap_vals = _fallback_perm_shap_values(
                        clf=clf,
                        X_background=X_fit,
                        X_explain=X_test_s,
                        max_evals=need_max_evals,
                        logger=logger,
                        shap_threads=shap_threads,
                    )
                else:
                    raise

        imp = _reduce_shap_to_importance(shap_vals, n_samples=X_test_s.shape[0], n_features=len(feats))

        df_imp = pd.DataFrame({"Feature": feats, "Importance": imp.astype(np.float64)})
        df_imp.to_csv(imp_csv, index=False)

        # cleanup
        try:
            import gc
            del shap_vals
            gc.collect()
        except Exception:
            pass

        meta = {
            "dataset": dataset,
            "block": int(bi),
            "n_features": int(len(feats)),
            "fit_samples": int(len(fit_idx)),
            "test_samples": int(len(test_idx)),
            "shap_rank_topn": int(shap_rank_topn),
            "shap_block_size": int(bs),
            "tail_block_added": bool(add_tail_block),
            "device": str(device),
            "n_estimators_requested": int(n_estimators),
            "device_used": str(used_device),
            "n_estimators_used": int(used_ne),
            "elapsed_sec": float(time.time() - t0),
        }
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        block_summ_rows.append(meta)

        reslog.log(dataset=dataset, stage="shap_block_done", block=bi, gpu_index=gpu_index, note=f"sec={meta['elapsed_sec']:.1f}")
        logger.info(f"[SHAP] done {dataset} M{bi:03d} time={meta['elapsed_sec']:.1f}s saved={imp_csv}")

    # merge all block importances (keep earlier duplicates; drop later duplicates)
    all_csv = sorted(shap_block_dir.glob("M*_importance.csv"))
    if len(all_csv) == 0:
        raise RuntimeError(f"[SHAP] no block importance found: {shap_block_dir}")

    df_list = []
    for p in all_csv:
        df = pd.read_csv(p)
        if "Feature" not in df.columns or ("Importance" not in df.columns and "ShapImportance" not in df.columns):
            raise RuntimeError(f"[SHAP] invalid importance csv: {p} cols={list(df.columns)}")
        if "Importance" not in df.columns and "ShapImportance" in df.columns:
            df = df.rename(columns={"ShapImportance": "Importance"})
        # derive block index from filename
        m = re.search(r"M(\d+)_", p.name)
        blk = int(m.group(1)) if m else -1
        df["Block"] = blk
        df_list.append(df[["Feature", "Importance", "Block"]])

    df_all = pd.concat(df_list, ignore_index=True)

    dup_n = int(df_all["Feature"].duplicated().sum())
    if dup_n > 0:
        logger.info(f"[SHAP] duplicated features found across blocks: {dup_n} (drop later duplicates)")
        df_all = df_all.drop_duplicates(subset=["Feature"], keep="first").reset_index(drop=True)

    # 기대 row 수: shap_rank_topn
    if len(df_all) != int(shap_rank_topn):
        logger.warning(f"[SHAP] merged rows mismatch: rows={len(df_all)} vs shap_rank_topn={shap_rank_topn}")

    # rank_pos: LR ranking position (1-indexed)
    rank_pos_map = {f: i + 1 for i, f in enumerate(lr_ranked_feats)}
    df_all["rank_pos"] = df_all["Feature"].map(rank_pos_map).astype(np.int64)

    df_all = df_all.rename(columns={"Importance": "ShapImportance"})
    df_all = df_all.sort_values("ShapImportance", ascending=False).reset_index(drop=True)
    df_all["Rank"] = np.arange(1, len(df_all) + 1, dtype=np.int64)

    df_all.to_csv(global_csv, index=False)
    logger.info(f"[SHAP] global rank saved: {global_csv} rows={len(df_all)}")

    # block summary 저장
    if len(block_summ_rows) > 0:
        df_s = pd.DataFrame(block_summ_rows)
        df_s.to_csv(global_dir / "shap_block_meta_summary.csv", index=False)

    # global meta
    with open(global_dir / "global_shap_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset,
                "shap_rank_topn": int(shap_rank_topn),
                "shap_block_size": int(bs),
                "tail_block_added": bool(add_tail_block),
                "dup_dropped": int(dup_n),
                "seed": int(seed),
                "n_estimators_requested": int(n_estimators),
                "device": str(device),
                "fit_max_samples": int(shap_fit_max_samples),
                "test_max_samples": int(shap_test_max_samples),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return global_csv

def load_shap_top_fixed(global_shap_csv: Path, fixed_top: int) -> List[str]:
    df = pd.read_csv(global_shap_csv)
    if "Feature" not in df.columns:
        raise KeyError(f"global_shap_rank.csv has no Feature column: {global_shap_csv}")
    return df["Feature"].astype(str).tolist()[:fixed_top]


# =========================================================
# Build blocks: SHAP top100 + LR tail400
# =========================================================
def build_blocks_shap_top_lr_tail(
    top_fixed: List[str],
    lr_ranked_feats: List[str],
    block_size: int,
    fixed_top: int,
    logger: logging.Logger,
):
    if len(top_fixed) != fixed_top:
        raise ValueError(f"top_fixed length mismatch: {len(top_fixed)} != {fixed_top}")

    tail = block_size - fixed_top
    top_set = set(top_fixed)
    tail_pool = [f for f in lr_ranked_feats if f not in top_set]

    n_blocks = len(tail_pool) // tail
    used = n_blocks * tail
    dropped = len(tail_pool) - used

    blocks = []
    for i in range(n_blocks):
        st = i * tail
        ed = st + tail
        chunk = tail_pool[st:ed]
        b = list(top_fixed) + list(chunk)
        if len(b) != block_size:
            raise ValueError(f"block size mismatch at {i+1}: {len(b)} != {block_size}")
        blocks.append(b)

    logger.info(f"[Blocks] fixed_top={fixed_top} tail={tail} blocks={len(blocks)} dropped_tail_remainder={dropped}")
    return blocks, dropped


# =========================================================
# Base probs per block (OOF) with caching
# =========================================================
def compute_base_probs_for_block(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_int: np.ndarray,
    y_test_int: np.ndarray,
    n_classes: int,
    feats: List[str],
    dataset: str,
    block_idx: int,
    out_dir: Path,
    n_folds: int,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
    reslog: ResourceCSVLogger,
    gpu_index: int,
    mode: str,
):
    cache_dir = out_dir / "base_npz" / mode / dataset
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"M{block_idx:03d}.npz"

    if npz_path.exists():
        return npz_path

    Xtr = X_train[feats].values.astype(np.float32)
    Xte = X_test[feats].values.astype(np.float32)

    # fold 수는 최소 클래스 개수보다 클 수 없게 조정 (클래스 누락 방지)
    binc = np.bincount(y_train_int.astype(np.int64), minlength=n_classes)
    min_count = int(binc.min()) if len(binc) > 0 else 0
    n_splits = min(int(n_folds), max(2, min_count)) if min_count > 0 else int(n_folds)
    if n_splits != int(n_folds):
        logger.info(f"[CV] n_folds adjusted: requested={n_folds} used={n_splits} (min_class_count={min_count})")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((Xtr.shape[0], n_classes), dtype=np.float32)

    t0 = time.time()
    reslog.log(dataset=dataset, stage="base_block_start", block=block_idx, gpu_index=gpu_index)

    used_device_last = device
    used_ne_last = n_estimators

    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xtr, y_train_int), start=1):
        X_tr = Xtr[tr_idx]
        y_tr = y_train_int[tr_idx]
        X_va = Xtr[va_idx]

        proba_va, used, _ = safe_fit_predict_proba_aligned(
            Xtr=X_tr,
            ytr=y_tr,
            Xte=X_va,
            n_classes=n_classes,
            device=device,
            n_estimators=n_estimators,
            seed=seed + fold,
            logger=logger,
            oom_fallback=True,
        )
        oof[va_idx] = proba_va
        used_device_last, used_ne_last = used
        reslog.log(dataset=dataset, stage="base_fold_done", block=block_idx, fold=fold, gpu_index=gpu_index)

    proba_te, used, latency_ms = safe_fit_predict_proba_aligned(
        Xtr=Xtr,
        ytr=y_train_int,
        Xte=Xte,
        n_classes=n_classes,
        device=device,
        n_estimators=n_estimators,
        seed=seed + 999,
        logger=logger,
        oom_fallback=True,
        measure_latency=True,
    )
    used_device_last, used_ne_last = used
    latency_ms_val = float(latency_ms) if (latency_ms is not None) else float('nan')

    elapsed = time.time() - t0
    logger.info(f"[BaseProb] {dataset} {mode} M{block_idx:03d} done. time={elapsed:.1f}s saved={npz_path}")

    np.savez_compressed(
        npz_path,
        train_prob=oof.astype(np.float32),
        test_prob=proba_te.astype(np.float32),
        y_train=y_train_int.astype(np.int64),
        y_test=y_test_int.astype(np.int64),
        n_classes=np.int64(n_classes),
        used_device=str(used_device_last),
        used_n_estimators=np.int64(used_ne_last),
        latency_ms_per_sample=np.float64(latency_ms_val),
        elapsed_sec=np.float64(elapsed),
    )
    reslog.log(dataset=dataset, stage="base_block_done", block=block_idx, gpu_index=gpu_index, note=f"sec={elapsed:.1f}")
    return npz_path


# =========================================================
# Stacking (k=1..K) with resume checkpoint
# =========================================================
def load_base_npz(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    return {
        "train_prob": d["train_prob"],
        "test_prob": d["test_prob"],
        "y_train": d["y_train"],
        "y_test": d["y_test"],
        "n_classes": int(d["n_classes"]),
        "used_device": str(d["used_device"]) if "used_device" in d else "",
        "used_n_estimators": int(d["used_n_estimators"]) if "used_n_estimators" in d else -1,
        "elapsed_sec": float(d["elapsed_sec"]) if "elapsed_sec" in d else np.nan,
    }


def run_stacking_for_dataset(
    dataset: str,
    base_npz_paths: List[Path],
    out_dir: Path,
    fixed_top: int,
    block_size: int,
    logger: logging.Logger,
    reslog: ResourceCSVLogger,
    mode: str,
    resume_csv: Path,
    meta_latency_warmup: int = 10,
    meta_latency_repeats: int = 500,
):
    """
    k=1..K까지 스태킹을 수행하고 metrics_by_k.csv 형태로 저장할 수 있는 DataFrame을 반환한다.

    - test 지표: 고정 split의 test(y_test)에서 평가
    - train 지표: meta를 train 전체(Z_tr)에 fit한 뒤 동일 Z_tr에서 평가 (in-sample)
      (Table 3의 Train vs Test 용도로 사용)
    """
    roc_dir = out_dir / "roc_npz" / mode / dataset
    roc_dir.mkdir(parents=True, exist_ok=True)

    blocks_data = [load_base_npz(p) for p in base_npz_paths]
    y_train = blocks_data[0]["y_train"]
    y_test = blocks_data[0]["y_test"]
    n_classes = int(blocks_data[0]["n_classes"])

    done_k = set()
    rows_prev = []
    if resume_csv.exists():
        try:
            df_prev = pd.read_csv(resume_csv)
            if "k" in df_prev.columns:
                done_k = set(df_prev["k"].astype(int).tolist())
                rows_prev = df_prev.to_dict("records")

            # 구버전 resume csv(Train metric 컬럼 없음)인 경우, Table 3 생성을 위해 재계산한다.
            if "train_f1_weighted" not in getattr(df_prev, "columns", []):
                logger.info("[Stack] resume csv is old (missing train_f1_weighted). Recompute all k.")
                done_k = set()
                rows_prev = []

            logger.info(f"[Stack] resume from {resume_csv} done_k={len(done_k)}")
        except Exception:
            logger.warning(f"[Stack] resume csv exists but failed to read: {resume_csv}")

    out_metrics = []
    t_stack_total0 = time.time()

    def _align_meta_proba(meta_model, proba_in: np.ndarray) -> np.ndarray:
        proba = np.asarray(proba_in, dtype=np.float32)
        if proba.ndim != 2:
            raise ValueError(f"meta proba ndim must be 2. got={proba.shape}")
        if proba.shape[1] == n_classes:
            return proba

        proba_full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
        cls = np.array(getattr(meta_model, "classes_", []), dtype=np.int64)
        for j, c in enumerate(cls.tolist()):
            if 0 <= int(c) < n_classes and j < proba.shape[1]:
                proba_full[:, int(c)] = proba[:, j]
        return proba_full

    def _compute_metrics(y_true: np.ndarray, proba: np.ndarray, prefix: str = "") -> dict:
        pred = np.argmax(proba, axis=1)
        out = {
            f"{prefix}accuracy": float(accuracy_score(y_true, pred)),
            f"{prefix}precision_weighted": float(precision_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}recall_weighted": float(recall_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        }
        try:
            auroc = roc_auc_score(y_true, proba, multi_class="ovr", average="weighted")
            out[f"{prefix}auroc_weighted_ovr"] = float(auroc) if np.isfinite(auroc) else np.nan
        except Exception as e:
            logger.warning(f"[AUROC] failed ({prefix}): {e}")
            out[f"{prefix}auroc_weighted_ovr"] = np.nan

        try:
            out[f"{prefix}logloss"] = float(log_loss(y_true, proba, labels=np.arange(n_classes)))
        except Exception:
            out[f"{prefix}logloss"] = np.nan
        return out

    for k in range(1, len(blocks_data) + 1):
        roc_path = roc_dir / f"k{k:03d}.npz"
        if (k in done_k) and roc_path.exists():
            continue

        reslog.log(dataset=dataset, stage="stack_k_start", k=k, gpu_index=0)
        t0 = time.time()

        Z_tr = np.concatenate([blocks_data[i]["train_prob"] for i in range(k)], axis=1)
        Z_te = np.concatenate([blocks_data[i]["test_prob"] for i in range(k)], axis=1)

        meta = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
        )

        t_fit0 = time.time()
        meta.fit(Z_tr, y_train)
        meta_fit_sec = float(time.time() - t_fit0)

        t_inf0 = time.time()
        proba_te = _align_meta_proba(meta, meta.predict_proba(Z_te))
        meta_infer_sec = float(time.time() - t_inf0)

        # train(in-sample) proba
        proba_tr = _align_meta_proba(meta, meta.predict_proba(Z_tr))

        # meta latency (per-sample, predict_proba on single row)
        meta_latency_ms = None
        try:
            if Z_te.shape[0] > 0:
                z_one = Z_te[:1]
                for _ in range(max(0, int(meta_latency_warmup))):
                    _ = meta.predict_proba(z_one)
                t_lat0 = time.perf_counter()
                for _ in range(max(1, int(meta_latency_repeats))):
                    _ = meta.predict_proba(z_one)
                dt = time.perf_counter() - t_lat0
                meta_latency_ms = float(dt * 1000.0 / max(1, int(meta_latency_repeats)))
        except Exception as e:
            logger.warning(f"[Latency] meta measure failed: {e}")
            meta_latency_ms = None

        # metrics
        met_train = _compute_metrics(y_train, proba_tr, prefix="train_")
        met_test = _compute_metrics(y_test, proba_te, prefix="")

        # ROC 저장 (test 기준)
        np.savez_compressed(
            roc_path,
            y_true=y_test.astype(np.int64),
            y_proba=proba_te.astype(np.float32),
            class_names=np.array([str(i) for i in range(n_classes)], dtype=object),
        )

        elapsed_k = float(time.time() - t0)

        row = {
            "dataset": dataset,
            "mode": mode,
            "k": int(k),
            "block_size": int(block_size),
            "fixed_top": int(fixed_top),
            "n_classes": int(n_classes),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "meta_fit_sec": float(meta_fit_sec),
            "meta_infer_sec": float(meta_infer_sec),
            "meta_latency_ms_per_sample": float(meta_latency_ms) if meta_latency_ms is not None else np.nan,
            "stack_time_sec": float(elapsed_k),
            "roc_npz": str(roc_path),
        }
        row.update(met_train)
        row.update(met_test)

        out_metrics.append(row)

        reslog.log(dataset=dataset, stage="stack_k_done", k=k, gpu_index=0, note=f"sec={elapsed_k:.2f}")
        if (k % 5 == 0) or (k == 1) or (k == len(blocks_data)):
            logger.info(
                f"[Stack] {dataset} {mode} k={k}/{len(blocks_data)} "
                f"train_f1_w={row['train_f1_weighted']:.4f} test_f1_w={row['f1_weighted']:.4f} "
                f"time={elapsed_k:.2f}s"
            )

        # 즉시 체크포인트 저장(누적)
        df_partial = pd.DataFrame(rows_prev + out_metrics)
        df_partial = df_partial.sort_values(["dataset", "k"]).drop_duplicates(subset=["dataset", "k"], keep="last")
        df_partial.to_csv(resume_csv, index=False)

    t_stack_total = time.time() - t_stack_total0
    logger.info(f"[Stack] {dataset} total stacking time={t_stack_total:.1f}s")

    df_all = pd.DataFrame(rows_prev + out_metrics)
    df_all = df_all.sort_values(["dataset", "k"]).drop_duplicates(subset=["dataset", "k"], keep="last")
    return df_all


# =========================================================
# Main per dataset

# =========================================================

# =========================================================
# Global permutation importance (topN) based on final stacking logloss
# =========================================================

def _fit_full_models_for_blocks(
    dataset: str,
    X_train: pd.DataFrame,
    y_train_int: np.ndarray,
    X_test: pd.DataFrame,
    blocks: List[List[str]],
    base_npz_paths: List[Path],
    n_classes: int,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
) -> Tuple[Dict[int, Any], Dict[int, np.ndarray], Dict[int, Dict[str, int]], Dict[int, Tuple[str, int]]]:
    """Fit full-train TabPFN models (one per block) for permutation importance."""
    clfs: Dict[int, Any] = {}
    Xte_blocks: Dict[int, np.ndarray] = {}
    feat_to_colidx: Dict[int, Dict[str, int]] = {}
    used_cfg: Dict[int, Tuple[str, int]] = {}

    # Prefer used config from base_npz (to match fallback as much as possible)
    npz_used = {}
    for i, p in enumerate(base_npz_paths, start=1):
        try:
            d = load_base_npz(p)
            npz_used[i] = (str(d.get('used_device', '')), int(d.get('used_n_estimators', -1)))
        except Exception:
            npz_used[i] = ('', -1)

    for i, feats in enumerate(blocks, start=1):
        Xtr = X_train[feats].values.astype(np.float32, copy=False)
        Xte = X_test[feats].values.astype(np.float32, copy=False)
        Xte_blocks[i] = Xte
        feat_to_colidx[i] = {f: j for j, f in enumerate(feats)}

        dev_i, ne_i = npz_used.get(i, ('', -1))
        dev_req = dev_i if dev_i else str(device)
        ne_req = ne_i if ne_i > 0 else int(n_estimators)

        logger.info(f"[PermImp] fit full model {dataset} M{i:03d} (device={dev_req} n_estimators={ne_req})")
        clf, used = safe_fit_tabpfn(
            Xtr=Xtr,
            ytr=y_train_int,
            device=str(dev_req),
            n_estimators=int(ne_req),
            seed=int(seed + 999),
            logger=logger,
            oom_fallback=True,
        )
        clfs[i] = clf
        used_cfg[i] = (str(used[0]), int(used[1]))
        if used_cfg[i] != (str(dev_req), int(ne_req)):
            logger.warning(f"[PermImp] fallback used for {dataset} M{i:03d}: requested=({dev_req},{ne_req}) used={used_cfg[i]}")

    return clfs, Xte_blocks, feat_to_colidx, used_cfg


def compute_perm_importance_topn_delta_logloss(
    dataset: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train_int: np.ndarray,
    y_test_int: np.ndarray,
    blocks: List[List[str]],
    base_npz_paths: List[Path],
    shap_global_csv: Path,
    topn: int,
    device: str,
    n_estimators: int,
    seed: int,
    out_dir: Path,
    logger: logging.Logger,
    force: bool = False,
) -> Optional[Path]:
    """Global permutation importance for topN candidates (delta test logloss)."""
    topn = int(topn)
    if topn <= 0:
        return None

    out_dir = Path(out_dir)
    pi_dir = out_dir / 'perm_importance' / dataset
    pi_dir.mkdir(parents=True, exist_ok=True)
    out_csv = pi_dir / f'perm_delta_logloss_top{topn}.csv'

    if out_csv.exists() and (not force):
        logger.info(f"[PermImp] exists: {out_csv} (skip, use --force_perm_importance)")
        return out_csv

    # used feature set (drop된 tail은 제외)
    used_features = set()
    for b in blocks:
        used_features.update(b)

    fixed_top_n = min(100, len(blocks[0]))
    fixed_top_set = set(blocks[0][:fixed_top_n])

    df_shap = pd.read_csv(shap_global_csv)
    if 'Feature' not in df_shap.columns:
        raise KeyError(f"global_shap csv has no Feature column: {shap_global_csv}")
    df_shap['Feature'] = df_shap['Feature'].astype(str)

    df_shap = df_shap[df_shap['Feature'].isin(used_features)].copy()
    cand_feats = df_shap['Feature'].tolist()

    if len(cand_feats) < topn:
        logger.warning(f"[PermImp] candidates reduced by used_features filter: {len(cand_feats)} < {topn}")
    cand_feats = cand_feats[:topn]

    # feature -> affected blocks
    feat_to_blocks = {f: [] for f in cand_feats}
    for bi, feats in enumerate(blocks, start=1):
        s = set(feats)
        for f in cand_feats:
            if f in s:
                feat_to_blocks[f].append(bi)

    # baseline meta (k=all)
    blocks_data = [load_base_npz(p) for p in base_npz_paths]
    n_classes = int(blocks_data[0]['n_classes'])

    Z_tr = np.concatenate([bd['train_prob'] for bd in blocks_data], axis=1)
    Z_te = np.concatenate([bd['test_prob'] for bd in blocks_data], axis=1)

    meta = LogisticRegression(max_iter=2000, solver='lbfgs')
    meta.fit(Z_tr, y_train_int)

    def _align_meta_proba(meta_model, proba_in: np.ndarray) -> np.ndarray:
        proba = np.asarray(proba_in, dtype=np.float32)
        if proba.shape[1] == n_classes:
            return proba
        proba_full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
        cls = np.array(getattr(meta_model, 'classes_', []), dtype=np.int64)
        for j, c in enumerate(cls.tolist()):
            if 0 <= int(c) < n_classes and j < proba.shape[1]:
                proba_full[:, int(c)] = proba[:, j]
        return proba_full

    proba_base = _align_meta_proba(meta, meta.predict_proba(Z_te))
    base_ll = float(log_loss(y_test_int, proba_base, labels=np.arange(n_classes)))
    logger.info(f"[PermImp] baseline test logloss (k=all): {base_ll:.6f}")

    # fit full models per block
    clfs, Xte_blocks, feat_to_colidx, used_cfg = _fit_full_models_for_blocks(
        dataset=dataset,
        X_train=X_train,
        y_train_int=y_train_int,
        X_test=X_test,
        blocks=blocks,
        base_npz_paths=base_npz_paths,
        n_classes=n_classes,
        device=device,
        n_estimators=n_estimators,
        seed=seed,
        logger=logger,
    )

    rng = np.random.default_rng(int(seed))
    n_test = int(Z_te.shape[0])

    out_rows = []
    t0 = time.time()

    for idx, f in enumerate(cand_feats, start=1):
        affected = feat_to_blocks.get(f, [])
        if not affected:
            continue

        perm_idx = rng.permutation(n_test)
        Z_mod = Z_te.copy()

        for bi in affected:
            clf = clfs[bi]
            Xblk = Xte_blocks[bi]
            j = feat_to_colidx[bi].get(f)
            if j is None:
                continue

            Xp = Xblk.copy()
            Xp[:, j] = Xp[perm_idx, j]
            pb = predict_proba_aligned(clf, Xp, n_classes=n_classes)

            s = (bi - 1) * n_classes
            e = s + n_classes
            Z_mod[:, s:e] = pb

        proba_perm = _align_meta_proba(meta, meta.predict_proba(Z_mod))
        ll_perm = float(log_loss(y_test_int, proba_perm, labels=np.arange(n_classes)))
        delta = float(ll_perm - base_ll)

        out_rows.append(
            {
                'Feature': str(f),
                'delta_logloss': delta,
                'baseline_logloss': base_ll,
                'perm_logloss': ll_perm,
                'n_blocks_affected': int(len(affected)),
                'is_fixed_top': int(1 if f in fixed_top_set else 0),
                'candidate_rank': int(idx),
            }
        )

        if (idx % 25 == 0) or (idx == 1) or (idx == len(cand_feats)):
            elapsed = time.time() - t0
            logger.info(f"[PermImp] {dataset} progress {idx}/{len(cand_feats)} elapsed_min={elapsed/60.0:.1f}")
            pd.DataFrame(out_rows).to_csv(out_csv, index=False)

    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    logger.info(f"[PermImp] saved: {out_csv} rows={len(out_rows)}")

    with open(pi_dir / f'perm_delta_logloss_top{topn}.meta.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'dataset': dataset,
                'topn': int(topn),
                'baseline_logloss': float(base_ll),
                'seed': int(seed),
                'device': str(device),
                'n_estimators_requested': int(n_estimators),
                'n_blocks': int(len(blocks)),
                'n_test': int(n_test),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return out_csv

def run_one_dataset(args, dataset: str, logger: logging.Logger, reslog: ResourceCSVLogger):
    mode = "shap_top100_lr_tail400_withshap"

    # dataset-level done checkpoint
    ds_metrics_csv = Path(args.out_dir) / "metrics_by_k_datasets" / f"{dataset}.csv"
    ds_metrics_csv.parent.mkdir(parents=True, exist_ok=True)


    # dataset-level skip
    # - 기본은 기존 metrics가 있으면 재계산을 생략
    # - 단, permutation importance를 계산해야 하면(perm_importance_topn>0) 아래 단계가 필요하므로 skip하지 않는다
    if ds_metrics_csv.exists() and (not args.force_dataset) and int(getattr(args, 'perm_importance_topn', 0)) <= 0 and (not bool(getattr(args, 'force_perm_importance', False))):
        logger.info(f"[Skip] dataset metrics exists: {ds_metrics_csv} (use --force_dataset to recompute)")
        return pd.read_csv(ds_metrics_csv)

    loader = DataLoader(dataset)
    X, y, cv_df = loader.load_data()
    if X is None:
        raise RuntimeError(f"failed to load dataset: {dataset}")

    X_train, X_test, y_train, y_test = split_train_test_by_cv(X, y, cv_df, args.split_col, logger)

    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train.astype(str)).astype(np.int64)
    y_test_int = le.transform(y_test.astype(str)).astype(np.int64)
    n_classes = len(le.classes_)
    logger.info(f"[{dataset}] classes={n_classes}")

    rank_csv = Path(args.rank_dir) / f"{dataset}_ranked.csv"
    if not rank_csv.exists():
        raise FileNotFoundError(f"rank csv not found: {rank_csv}")

    df_rank = pd.read_csv(rank_csv)
    if "Feature" not in df_rank.columns:
        raise KeyError(f"rank csv has no Feature column: {rank_csv} cols={list(df_rank.columns)}")

    rank_feats_raw = df_rank["Feature"].astype(str).tolist()
    logger.info(f"[{dataset}] rank_csv={rank_csv}")
    logger.info(f"[{dataset}] rank_rows={len(rank_feats_raw)}")

    lr_ranked_feats = map_rank_features_to_xcols(rank_feats_raw, X.columns.tolist(), logger)
    if len(lr_ranked_feats) < args.block_size:
        raise RuntimeError(f"lr_ranked_feats too short after mapping: {len(lr_ranked_feats)} < {args.block_size}")

    # --- SHAP global ranking (compute or load) ---
    shap_global_csv = compute_shap_global_ranking(
        dataset=dataset,
        X_train=X_train,
        y_train_int=y_train_int,
        lr_ranked_feats=lr_ranked_feats,
        out_dir=Path(args.out_dir),
        shap_block_size=args.shap_block_size,
        shap_rank_topn=args.shap_rank_topn,
        shap_fit_max_samples=args.shap_fit_max_samples,
        shap_test_max_samples=args.shap_test_max_samples,
        device=args.device,
        n_estimators=int(args.shap_n_estimators),
        seed=args.seed,
        logger=logger,
        reslog=reslog,
        gpu_index=args.gpu_index,
        expect_total_features=args.expect_total_features,
        strict_feature_count=args.strict_feature_count,
        force=args.force_shap,
        shap_threads=args.shap_threads,
    )

    top_fixed = load_shap_top_fixed(shap_global_csv, args.fixed_top)

    # 안전하게 X 컬럼에 존재하는 것만 유지 (혹시라도 꼬임 방지)
    top_fixed = [f for f in top_fixed if f in X.columns]
    if len(top_fixed) < args.fixed_top:
        raise RuntimeError(f"top_fixed mapped to X too short: {len(top_fixed)} < {args.fixed_top}")
    top_fixed = top_fixed[: args.fixed_top]
    logger.info(f"[{dataset}] shap_top_fixed ready: {shap_global_csv}")

    # --- build stacking blocks ---
    blocks, dropped_tail = build_blocks_shap_top_lr_tail(
        top_fixed=top_fixed,
        lr_ranked_feats=lr_ranked_feats,
        block_size=args.block_size,
        fixed_top=args.fixed_top,
        logger=logger,
    )

    blocks_dir = Path(args.out_dir) / "blocks" / dataset
    blocks_dir.mkdir(parents=True, exist_ok=True)
    with open(blocks_dir / "blocks_shapTop100_lrTail400.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset,
                "mode": mode,
                "block_size": args.block_size,
                "fixed_top": args.fixed_top,
                "n_blocks": len(blocks),
                "dropped_tail_remainder": int(dropped_tail),
                "rank_csv": str(rank_csv),
                "shap_global_csv": str(shap_global_csv),
                "shap_rank_topn": int(args.shap_rank_topn),
                "top_fixed": top_fixed,
                "blocks": blocks,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # --- base probs per block ---
    base_npz_paths = []
    for i, feats in enumerate(blocks, start=1):
        p = compute_base_probs_for_block(
            X_train=X_train,
            X_test=X_test,
            y_train_int=y_train_int,
            y_test_int=y_test_int,
            n_classes=n_classes,
            feats=feats,
            dataset=dataset,
            block_idx=i,
            out_dir=Path(args.out_dir),
            n_folds=args.n_folds,
            device=args.device,
            n_estimators=args.n_estimators,
            seed=args.seed,
            logger=logger,
            reslog=reslog,
            gpu_index=args.gpu_index,
            mode=mode,
        )
        base_npz_paths.append(p)
        if i % 5 == 0 or i == 1 or i == len(blocks):
            logger.info(f"[{dataset}] base probs cached: {i}/{len(blocks)}")

    # --- stacking with resume ---
    df_metrics = run_stacking_for_dataset(
        dataset=dataset,
        base_npz_paths=base_npz_paths,
        out_dir=Path(args.out_dir),
        fixed_top=args.fixed_top,
        block_size=args.block_size,
        logger=logger,
        reslog=reslog,
        mode=mode,
        resume_csv=ds_metrics_csv,
    )

    df_metrics.to_csv(ds_metrics_csv, index=False)
    logger.info(f"[Done] {dataset} saved dataset metrics: {ds_metrics_csv}")


    # --- optional: global permutation importance (delta logloss; topN candidates) ---
    if int(getattr(args, 'perm_importance_topn', 0)) > 0:
        try:
            compute_perm_importance_topn_delta_logloss(
                dataset=dataset,
                X_train=X_train,
                X_test=X_test,
                y_train_int=y_train_int,
                y_test_int=y_test_int,
                blocks=blocks,
                base_npz_paths=base_npz_paths,
                shap_global_csv=Path(shap_global_csv),
                topn=int(args.perm_importance_topn),
                device=args.device,
                n_estimators=args.n_estimators,
                seed=args.seed,
                out_dir=Path(args.out_dir),
                logger=logger,
                force=bool(getattr(args, 'force_perm_importance', False)),
            )
        except Exception as e:
            logger.warning(f'[PermImp] failed: {e}')
    return df_metrics



# =========================================================
# Paper Tables (3,5,6) builder
# =========================================================

def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_glob_one(glob_list: List[Path]) -> Optional[Path]:
    return glob_list[0] if len(glob_list) > 0 else None


def _sum_shap_elapsed_sec(out_dir: Path, dataset: str) -> float:
    """
    Anchor(SHAP) 단계 시간(초) 합산
    - shap_blocks_top*/<dataset>/M*_meta.json 의 elapsed_sec 합
    """
    # 가장 가능성 높은 디렉토리부터 탐색
    cand_dirs = sorted(out_dir.glob(f"shap_blocks_top*/{dataset}"))
    if not cand_dirs:
        return float("nan")

    # 여러 개면 가장 최근 수정된 것을 우선 사용
    cand_dirs = sorted(cand_dirs, key=lambda p: p.stat().st_mtime, reverse=True)
    ds_dir = cand_dirs[0]

    meta_paths = sorted(ds_dir.glob("M*_meta.json"))
    if not meta_paths:
        return float("nan")

    total = 0.0
    for mp in meta_paths:
        try:
            d = _read_json(mp)
            total += float(d.get("elapsed_sec", 0.0))
        except Exception:
            continue
    return float(total)


def _sum_base_elapsed_sec(out_dir: Path, mode: str, dataset: str, k: int) -> float:
    base_dir = out_dir / "base_npz" / mode / dataset
    total = 0.0
    for i in range(1, k + 1):
        p = base_dir / f"M{i:03d}.npz"
        if not p.exists():
            return float("nan")
        d = np.load(p, allow_pickle=True)
        total += float(d.get("elapsed_sec", np.nan))
    return float(total)


def _sum_base_latency_ms(out_dir: Path, mode: str, dataset: str, k: int) -> float:
    base_dir = out_dir / "base_npz" / mode / dataset
    total = 0.0
    for i in range(1, k + 1):
        p = base_dir / f"M{i:03d}.npz"
        if not p.exists():
            return float("nan")
        d = np.load(p, allow_pickle=True)
        v = d.get("latency_ms_per_sample", np.nan)
        try:
            fv = float(v)
        except Exception:
            fv = float("nan")
        total += fv
    return float(total)


def make_paper_tables_3_5_6(
    out_dir: Path,
    datasets: List[str],
    mode: str,
    k_latency: int = 15,
    k_time: int = 15,
    logger: Optional[logging.Logger] = None,
):
    """
    Table 3/5/6 생성을 위한 CSV를 out_dir/paper_tables 에 저장한다.

    필요한 입력:
    - out_dir/metrics_by_k.csv (스태킹 결과)
    - out_dir/base_npz/<mode>/<dataset>/M*.npz (base block OOF+test + elapsed + latency)
    - out_dir/shap_blocks_top*/<dataset>/M*_meta.json (SHAP elapsed)
    """
    out_tables = out_dir / "paper_tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    metrics_csv = out_dir / "metrics_by_k.csv"
    if not metrics_csv.exists():
        raise FileNotFoundError(f"metrics_by_k.csv not found: {metrics_csv}")

    df = pd.read_csv(metrics_csv)

    # --------------------------
    # Table 3: Train vs Test F1 across K
    # --------------------------
    df3 = df[df["dataset"].isin(datasets)].copy()
    if "train_f1_weighted" not in df3.columns:
        raise RuntimeError("train_f1_weighted column missing. Re-run stacking with updated script.")

    df3_long = df3[["dataset", "k", "train_f1_weighted", "f1_weighted"]].rename(
        columns={"train_f1_weighted": "train_f1_w", "f1_weighted": "test_f1_w"}
    )
    df3_long.to_csv(out_tables / "table3_f1_convergence_long.csv", index=False)

    # wide format (row=k, columns=dataset_train/dataset_test + averages)
    ks = sorted(df3_long["k"].unique().tolist())
    wide = {"k": ks}
    for ds in datasets:
        sub = df3_long[df3_long["dataset"] == ds].set_index("k")
        wide[f"{ds}_train"] = [float(sub.loc[k, "train_f1_w"]) if k in sub.index else np.nan for k in ks]
        wide[f"{ds}_test"] = [float(sub.loc[k, "test_f1_w"]) if k in sub.index else np.nan for k in ks]

    wide_df = pd.DataFrame(wide)
    # average columns (train/test)
    train_cols = [c for c in wide_df.columns if c.endswith("_train")]
    test_cols = [c for c in wide_df.columns if c.endswith("_test")]
    wide_df["Average_train"] = wide_df[train_cols].mean(axis=1)
    wide_df["Average_test"] = wide_df[test_cols].mean(axis=1)
    wide_df.to_csv(out_tables / "table3_f1_convergence_wide.csv", index=False)

    # --------------------------
    # Table 5: time breakdown (exclude Rank time)
    # --------------------------
    rows5 = []
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue

        # use row at k_time (fallback to max k)
        if (sub["k"] == k_time).any():
            row_k = sub[sub["k"] == k_time].iloc[0]
            k_used = int(k_time)
        else:
            row_k = sub.sort_values("k").iloc[-1]
            k_used = int(row_k["k"])

        n_total = int(row_k.get("n_train", 0)) + int(row_k.get("n_test", 0))
        t_anchor = _sum_shap_elapsed_sec(out_dir, ds)
        t_stack = _sum_base_elapsed_sec(out_dir, mode, ds, k_used)
        t_meta = float(row_k.get("stack_time_sec", np.nan))  # includes meta fit+infer+metrics
        total_sec = (t_anchor if np.isfinite(t_anchor) else 0.0) + (t_stack if np.isfinite(t_stack) else 0.0) + (t_meta if np.isfinite(t_meta) else 0.0)

        rows5.append(
            {
                "dataset": ds,
                "samples_total": n_total,
                "k": k_used,
                "anchor_shap_sec": t_anchor,
                "stack_base_sec": t_stack,
                "meta_stage_sec": t_meta,
                "total_time_min": float(total_sec / 60.0) if np.isfinite(total_sec) else np.nan,
            }
        )

    df5 = pd.DataFrame(rows5)
    df5.to_csv(out_tables / f"table5_time_breakdown_k{k_time}.csv", index=False)

    # --------------------------
    # Table 6: inference latency (per sample)
    # --------------------------
    rows6 = []
    for ds in datasets:
        sub = df[(df["dataset"] == ds) & (df["k"] == k_latency)]
        if sub.empty:
            # fallback to max k row
            sub = df[df["dataset"] == ds].sort_values("k").tail(1)

        if sub.empty:
            continue

        row_k = sub.iloc[0]
        k_used = int(row_k["k"])

        # single model latency = M1
        base_dir = out_dir / "base_npz" / mode / ds
        p1 = base_dir / "M001.npz"
        if p1.exists():
            d1 = np.load(p1, allow_pickle=True)
            single_lat = float(d1.get("latency_ms_per_sample", np.nan))
        else:
            single_lat = np.nan

        ens_lat_base = _sum_base_latency_ms(out_dir, mode, ds, k_used)
        meta_lat = float(row_k.get("meta_latency_ms_per_sample", np.nan))
        ens_lat = (ens_lat_base if np.isfinite(ens_lat_base) else 0.0) + (meta_lat if np.isfinite(meta_lat) else 0.0)

        rows6.append(
            {
                "dataset": ds,
                "k": k_used,
                "single_model_latency_ms": single_lat,
                "ensemble_latency_ms": float(ens_lat) if np.isfinite(ens_lat) else np.nan,
            }
        )

    df6 = pd.DataFrame(rows6)
    df6.loc[len(df6)] = {
        "dataset": "Average",
        "k": k_latency,
        "single_model_latency_ms": df6["single_model_latency_ms"].mean(),
        "ensemble_latency_ms": df6["ensemble_latency_ms"].mean(),
    }
    df6.to_csv(out_tables / f"table6_latency_k{k_latency}.csv", index=False)

    if logger:
        logger.info(f"[PaperTables] saved: {out_tables}")
def main():
    parser = argparse.ArgumentParser()

    # datasets
    parser.add_argument("--datasets", nargs="+", required=True)

    # fixed split
    parser.add_argument("--split_col", type=str, default="R1:F1")

    # LR ranked feature csv directory
    parser.add_argument("--rank_dir", type=str, required=True)

    # output
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(Config.RESULT_DIR / "stacking_shap_top100_lr400_withshap"),
    )

    # block config
    parser.add_argument("--block_size", type=int, default=500)
    parser.add_argument("--fixed_top", type=int, default=100)

    # TabPFN
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gpu_index", type=int, default=0)
    parser.add_argument("--n_estimators", type=int, default=32)
    parser.add_argument("--shap_n_estimators", type=int, default=8, help="TabPFN n_estimators for SHAP stage only (stacking uses --n_estimators)")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    # CPU/SHAP runtime limits (shared server safety; per process)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--shap_threads", type=int, default=4)
    parser.add_argument("--torch_threads", type=int, default=1)

    # SHAP config
    parser.add_argument("--shap_block_size", type=int, default=500)
    parser.add_argument("--shap_rank_topn", type=int, default=20531)   # LR ranked에서 SHAP에 사용할 상위 N (기본: 전체)
    parser.add_argument("--shap_fit_max_samples", type=int, default=1024)   # 0이면 full train 사용
    parser.add_argument("--shap_test_max_samples", "--shap_eval", type=int, default=100)   # SHAP 계산에 쓰는 샘플 수 (alias: --shap_eval)
    parser.add_argument("--force_shap", action="store_true")
    parser.add_argument("--force_dataset", action="store_true")

    # Permutation importance (global delta logloss on test, k=all blocks)
    parser.add_argument("--perm_importance_topn", type=int, default=0)
    parser.add_argument("--force_perm_importance", action="store_true", default=False)

    # strict feature count check (optional)
    parser.add_argument("--expect_total_features", type=int, default=20531)
    parser.add_argument("--strict_feature_count", action="store_true", default=False)

    # paper tables (3,5,6)
    parser.add_argument("--no_make_paper_tables", action="store_true", default=False)
    parser.add_argument("--paper_k_time", type=int, default=15)
    parser.add_argument("--paper_k_latency", type=int, default=15)

    args = parser.parse_args()

    Config.makedirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # logs
    log_path = out_dir / "run_shapTop100_lrTail400_withshap.log"
    logger = build_logger(log_path)

    # Apply runtime CPU limits (per process)
    apply_cpu_limits(args.cpu_threads, args.torch_threads, logger)

    # resource samples
    res_csv = out_dir / "stats" / "resource_samples.csv"
    reslog = ResourceCSVLogger(res_csv)

    logger.info(f"[Run] datasets={args.datasets}")
    logger.info(f"[Run] rank_dir={args.rank_dir}")
    logger.info(f"[Run] out_dir={args.out_dir}")
    logger.info(f"[Run] device={args.device} stack_n_estimators={args.n_estimators} shap_n_estimators={args.shap_n_estimators} n_folds={args.n_folds} seed={args.seed}")
    logger.info(f"[Run] SHAP topN={args.shap_rank_topn} block_size={args.shap_block_size} fit_max={args.shap_fit_max_samples} test_max={args.shap_test_max_samples}")
    logger.info("=" * 80)

    all_rows = []
    with get_threadpool_context(args.cpu_threads):
        for ds in args.datasets:
            logger.info(f"[Start] {ds}")
            reslog.log(dataset=ds, stage="dataset_start", gpu_index=args.gpu_index)
            df_ds = run_one_dataset(args, ds, logger, reslog)
            all_rows.append(df_ds)
            reslog.log(dataset=ds, stage="dataset_done", gpu_index=args.gpu_index)


    df_all = pd.concat(all_rows, ignore_index=True)
    metrics_csv = out_dir / "metrics_by_k.csv"
    df_all.to_csv(metrics_csv, index=False)
    logger.info(f"[Done] saved metrics: {metrics_csv}")

    if not args.no_make_paper_tables:
        try:
            make_paper_tables_3_5_6(
                out_dir=out_dir,
                datasets=args.datasets,
                mode="shap_top100_lr_tail400_withshap",
                k_time=int(args.paper_k_time),
                k_latency=int(args.paper_k_latency),
                logger=logger,
            )
        except Exception as e:
            logger.warning(f"[PaperTables] failed: {e}")


if __name__ == "__main__":
    main()
