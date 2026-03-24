# -*- coding: utf-8 -*-
"""
combined_ranking_stacking.py

3-Tier Combined Ranking + TabPFN Stacking Pipeline

목적
- 3단계 통합 랭킹 생성: SHAP(1-500) -> RF Gini(501-6000) -> LR(6001+)
- 통합 랭킹 기준 anchor 100 + tail 400 = 500개 블록으로 TabPFN 스태킹 수행

파이프라인
1. LR 랭킹 상위 500개 feature에 대해 TabPFN SHAP importance 계산
2. RF Gini ranking (03_20 결과) 로드, Tier 1 중복 제거
3. LR ranking에서 Tier 1,2 제거 -> Tier 3
4. 통합 랭킹 파일 생성
5. Anchor(top100) + Tail(400) 블록 구성 후 TabPFN 스태킹

블록 생성 규칙
- fixed_top = 통합 랭킹 상위 100
- tail_pool = 통합 랭킹에서 fixed_top 제거 후 남은 리스트
- M_i = fixed_top + tail_pool[(i-1)*400 : i*400]

의존
- config.py, data_loader.py
- tabpfn, torch
- tabpfn_extensions (SHAP)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("BLIS_NUM_THREADS", "4")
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
    cpu_threads = max(1, int(cpu_threads))
    torch_threads = max(1, int(torch_threads))
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"
    ]:
        os.environ[k] = str(cpu_threads)
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    try:
        torch.set_num_threads(torch_threads)
        torch.set_num_interop_threads(torch_threads)
    except Exception:
        pass
    if logger:
        logger.info(f"[CPU] limits applied: cpu_threads={cpu_threads} torch_threads={torch_threads} loky_max_cpu=1")


def get_threadpool_context(cpu_threads: int):
    if threadpool_limits is None:
        return nullcontext()
    return threadpool_limits(limits=max(1, int(cpu_threads)))


def get_shap_backend_context(shap_threads: int):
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
# Feature ID mapping
# =========================================================
_ID_RANK_UNDERSCORE = re.compile(r"_(\d+)_$")
_ID_COLON_DIGITS = re.compile(r":(\d+):$")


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
    x_set = set(x_cols)
    id_to_col, dup = build_id_to_xcol_map(x_cols)
    if len(dup) > 0:
        logger.info(f"[FeatureMap] duplicated ids in X: {len(dup)} (kept first only)")

    mapped: List[str] = []
    missing = 0
    seen = set()

    for rf in rank_feats:
        rf = str(rf)
        if rf in x_set:
            col = rf
        else:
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
# Train/test split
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
        raise ValueError("Empty train or test split.")

    logger.info(f"train={X_train.shape}, test={X_test.shape}")
    return X_train, X_test, y_train, y_test


# =========================================================
# System resource snapshots
# =========================================================
def _safe_import_psutil():
    try:
        import psutil  # type: ignore
        return psutil
    except Exception:
        return None


def _parse_nvidia_smi_csv_line(line: str) -> Dict[str, float]:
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
    try:
        cmd = [
            "nvidia-smi",
            f"--id={gpu_index}",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            return _parse_nvidia_smi_csv_line(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return {}


def get_cpu_snapshot() -> Dict[str, Any]:
    psutil = _safe_import_psutil()
    if psutil is None:
        return {}
    try:
        mem = psutil.virtual_memory()
        return {
            "cpu_pct": float(psutil.cpu_percent(interval=0)),
            "mem_used_mb": float(mem.used / 1024 / 1024),
            "mem_total_mb": float(mem.total / 1024 / 1024),
            "mem_pct": float(mem.percent),
        }
    except Exception:
        return {}


class ResourceCSVLogger:
    _fieldnames = [
        "timestamp", "dataset", "stage", "block", "fold", "k", "note",
        "cpu_pct", "mem_used_mb", "mem_total_mb", "mem_pct",
        "gpu_util_pct", "gpu_mem_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
    ]

    def __init__(self, csv_path: Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()

    def log(self, dataset: str = "", stage: str = "", block=None, fold=None, k=None, gpu_index: int = 0, note: str = ""):
        row = {
            "timestamp": datetime.now().isoformat(),
            "dataset": dataset,
            "stage": stage,
            "block": "" if block is None else int(block),
            "fold": "" if fold is None else int(fold),
            "k": "" if k is None else int(k),
            "note": note,
        }
        row.update(get_cpu_snapshot())
        row.update(get_gpu_snapshot(gpu_index=gpu_index))
        for k2 in self._fieldnames:
            if k2 not in row:
                row[k2] = ""
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames)
            w.writerow(row)


# =========================================================
# TabPFN safe wrapper
# =========================================================
def make_tabpfn(device: str, n_estimators: int, seed: int):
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
    tries = [(device, n_estimators)]
    if oom_fallback:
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
    if X_one.ndim != 2 or X_one.shape[0] != 1:
        raise ValueError(f"X_one must be shape (1, n_features). got={X_one.shape}")
    for _ in range(max(0, int(warmup))):
        _sync_cuda_if_needed(device)
        _ = predict_proba_aligned(clf, X_one, n_classes=n_classes)
        _sync_cuda_if_needed(device)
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
    clf, used = safe_fit_tabpfn(
        Xtr=Xtr, ytr=ytr, device=device, n_estimators=n_estimators,
        seed=seed, logger=logger, oom_fallback=oom_fallback,
    )
    latency_ms = None
    if bool(measure_latency) and Xte.shape[0] > 0:
        try:
            X_one = Xte[:1].astype(np.float32, copy=False)
            latency_ms = measure_single_sample_latency_ms(
                clf=clf, X_one=X_one, n_classes=n_classes,
                device=used[0], warmup=latency_warmup, repeats=latency_repeats,
            )
        except Exception as e:
            logger.warning(f"[Latency] measure failed: {e}")
            latency_ms = None
    proba_full = predict_proba_aligned(clf, Xte, n_classes=n_classes)
    return proba_full, used, latency_ms


# =========================================================
# TabPFN SHAP backend
# =========================================================
def resolve_tabpfn_shap_getter(logger: logging.Logger):
    try:
        from tabpfn_extensions import interpretability  # type: ignore
        if hasattr(interpretability, "shap") and hasattr(interpretability.shap, "get_shap_values"):
            logger.info("[SHAP] backend: tabpfn_extensions.interpretability.shap.get_shap_values")
            return interpretability.shap.get_shap_values
    except Exception:
        pass
    try:
        from tabpfn_extensions.interpretability.shap import get_shap_values  # type: ignore
        logger.info("[SHAP] backend: tabpfn_extensions.interpretability.shap.get_shap_values (direct)")
        return get_shap_values
    except Exception:
        pass
    raise ImportError("TabPFN SHAP backend not found. tabpfn_extensions 설치 확인 필요.")


def _reduce_shap_to_importance(shap_vals: Any, n_samples: int, n_features: int) -> np.ndarray:
    def _to_np(v: Any) -> np.ndarray:
        if hasattr(v, "values"):
            v = v.values
        return np.asarray(v)

    sv = shap_vals
    if isinstance(sv, (list, tuple)):
        arrs = [_to_np(x) for x in sv]
        if len(arrs) > 0 and all(a.ndim == 2 for a in arrs):
            sv = np.stack(arrs, axis=2)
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
        raise ValueError(f"Unexpected SHAP shape: {sv.shape}")

    if imp.shape[0] != n_features:
        raise ValueError(f"SHAP importance size mismatch: {imp.shape[0]} != n_features={n_features}")
    return imp.astype(np.float64, copy=False)


def _min_max_evals_for_permutation(n_features: int) -> int:
    return int(2 * int(n_features) + 1)


def _fallback_perm_shap_values(
    clf: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    max_evals: int,
    logger: logging.Logger,
    shap_threads: int = 1,
) -> Any:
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
    n = len(y_int)
    if max_n <= 0 or max_n >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.RandomState(seed)
    idx_all = np.arange(n, dtype=np.int64)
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
# SHAP: top-500 ranking (single block)
# =========================================================
def compute_shap_ranking_top500(
    dataset: str,
    X_train: pd.DataFrame,
    y_train_int: np.ndarray,
    top500_feats: List[str],
    out_dir: Path,
    shap_fit_max_samples: int,
    shap_test_max_samples: int,
    device: str,
    n_estimators: int,
    seed: int,
    logger: logging.Logger,
    reslog: ResourceCSVLogger,
    gpu_index: int,
    force: bool,
    shap_threads: int,
) -> Tuple[Path, List[str]]:
    """
    LR 상위 500개 feature에 대해 TabPFN SHAP importance를 계산하고
    SHAP 기준으로 재정렬한 리스트를 반환한다.
    """
    out_dir = Path(out_dir)
    global_dir = out_dir / "shap_global" / dataset
    global_dir.mkdir(parents=True, exist_ok=True)
    global_csv = global_dir / "global_shap_rank.csv"

    if global_csv.exists() and not force:
        logger.info(f"[SHAP] global cache exists: {global_csv} (skip)")
        df = pd.read_csv(global_csv)
        return global_csv, df["Feature"].astype(str).tolist()

    logger.info(f"[SHAP] computing SHAP for top {len(top500_feats)} features on {dataset}")
    reslog.log(dataset=dataset, stage="shap_start", gpu_index=gpu_index)

    get_shap_values = resolve_tabpfn_shap_getter(logger)

    t0 = time.time()

    fit_idx = stratified_subsample_indices(y_train_int, max_n=shap_fit_max_samples, seed=seed + 17)
    test_idx = stratified_subsample_indices(y_train_int, max_n=shap_test_max_samples, seed=seed + 19)

    X_fit = X_train[top500_feats].values[fit_idx].astype(np.float32)
    y_fit = y_train_int[fit_idx].astype(np.int64)
    X_test_s = X_train[top500_feats].values[test_idx].astype(np.float32)

    clf, used = safe_fit_tabpfn(
        Xtr=X_fit, ytr=y_fit, device=device, n_estimators=n_estimators,
        seed=seed, logger=logger, oom_fallback=True,
    )
    used_device, used_ne = used
    if (used_device != device) or (used_ne != n_estimators):
        logger.warning(f"[SHAP] fallback: device={used_device} n_estimators={used_ne}")

    need_max_evals = _min_max_evals_for_permutation(len(top500_feats))

    with get_shap_backend_context(shap_threads):
        try:
            shap_vals = get_shap_values(
                clf, X_test_s, attribute_names=list(top500_feats), max_evals=need_max_evals,
            )
        except TypeError:
            try:
                shap_vals = get_shap_values(clf, X_test_s, max_evals=need_max_evals)
            except TypeError:
                shap_vals = get_shap_values(clf, X_test_s)
        except ValueError as e:
            msg = str(e)
            if "max_evals" in msg:
                logger.warning(f"[SHAP] backend max_evals too low. fallback to direct permutation.")
                shap_vals = _fallback_perm_shap_values(
                    clf=clf, X_background=X_fit, X_explain=X_test_s,
                    max_evals=need_max_evals, logger=logger, shap_threads=shap_threads,
                )
            else:
                raise

    imp = _reduce_shap_to_importance(shap_vals, n_samples=X_test_s.shape[0], n_features=len(top500_feats))

    # cleanup
    try:
        import gc
        del shap_vals
        gc.collect()
    except Exception:
        pass

    df_result = pd.DataFrame({
        "Feature": top500_feats,
        "ShapImportance": imp.astype(np.float64),
    })
    df_result = df_result.sort_values("ShapImportance", ascending=False).reset_index(drop=True)
    df_result["Rank"] = np.arange(1, len(df_result) + 1, dtype=np.int64)
    df_result.to_csv(global_csv, index=False)

    elapsed = time.time() - t0

    meta = {
        "dataset": dataset,
        "n_features": len(top500_feats),
        "fit_samples": int(len(fit_idx)),
        "test_samples": int(len(test_idx)),
        "device_used": str(used_device),
        "n_estimators_used": int(used_ne),
        "elapsed_sec": float(elapsed),
        "seed": int(seed),
    }
    with open(global_dir / "global_shap_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    reslog.log(dataset=dataset, stage="shap_done", gpu_index=gpu_index, note=f"sec={elapsed:.1f}")
    logger.info(f"[SHAP] done {dataset} time={elapsed:.1f}s saved={global_csv}")

    shap_ranked_feats = df_result["Feature"].astype(str).tolist()
    return global_csv, shap_ranked_feats


# =========================================================
# 3-Tier Combined Ranking
# =========================================================
def build_combined_ranking(
    dataset: str,
    shap_ranked_feats: List[str],
    gini_csv_path: Path,
    lr_ranked_feats: List[str],
    x_cols: List[str],
    out_dir: Path,
    logger: logging.Logger,
    force: bool = False,
) -> Tuple[Path, List[str]]:
    """
    3-tier merge:
      Tier 1 (rank 1-500):   SHAP importance order
      Tier 2 (rank 501-6000): RF Gini (excluding Tier 1)
      Tier 3 (rank 6001+):   LR (excluding Tier 1 & 2)
    """
    combined_dir = out_dir / "combined_ranking" / dataset
    combined_dir.mkdir(parents=True, exist_ok=True)
    combined_csv = combined_dir / "combined_ranking.csv"

    if combined_csv.exists() and not force:
        logger.info(f"[CombinedRank] cache exists: {combined_csv} (skip)")
        df = pd.read_csv(combined_csv)
        return combined_csv, df["Feature"].astype(str).tolist()

    # Tier 1: SHAP top 500
    tier1 = list(shap_ranked_feats)
    tier1_set = set(tier1)
    logger.info(f"[CombinedRank] Tier1 (SHAP): {len(tier1)} features")

    # Tier 2: RF Gini (exclude Tier 1)
    df_gini = pd.read_csv(gini_csv_path)
    gini_feats_raw = df_gini["Feature"].astype(str).tolist()

    # Map Gini features to X column names
    x_set = set(x_cols)
    id_to_col, _ = build_id_to_xcol_map(x_cols)
    tier2 = []
    tier2_set = set()
    for gf in gini_feats_raw:
        gf = str(gf)
        if gf in x_set:
            col = gf
        else:
            rid = extract_rank_id(gf)
            if rid is None:
                continue
            col = id_to_col.get(rid)
            if col is None:
                continue
        if col in tier1_set or col in tier2_set:
            continue
        tier2_set.add(col)
        tier2.append(col)

    logger.info(f"[CombinedRank] Tier2 (RF Gini): {len(tier2)} features")

    # Tier 3: LR remaining
    used = tier1_set | tier2_set
    tier3 = [f for f in lr_ranked_feats if f not in used]
    logger.info(f"[CombinedRank] Tier3 (LR): {len(tier3)} features")

    # Combine
    combined = tier1 + tier2 + tier3
    tiers = (["SHAP"] * len(tier1) + ["RF_Gini"] * len(tier2) + ["LR"] * len(tier3))

    df_out = pd.DataFrame({
        "Rank": range(1, len(combined) + 1),
        "Feature": combined,
        "Tier": tiers,
    })
    df_out.to_csv(combined_csv, index=False)

    # Save metadata
    meta = {
        "dataset": dataset,
        "tier1_shap_count": len(tier1),
        "tier2_gini_count": len(tier2),
        "tier3_lr_count": len(tier3),
        "total_features": len(combined),
        "gini_csv": str(gini_csv_path),
    }
    with open(combined_dir / "combined_ranking_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"[CombinedRank] saved: {combined_csv} total={len(combined)}")
    return combined_csv, combined


# =========================================================
# Build blocks: anchor top100 + tail 400
# =========================================================
def build_blocks_anchor_tail(
    top_fixed: List[str],
    combined_ranked_feats: List[str],
    block_size: int,
    fixed_top: int,
    logger: logging.Logger,
):
    if len(top_fixed) != fixed_top:
        raise ValueError(f"top_fixed length mismatch: {len(top_fixed)} != {fixed_top}")

    tail = block_size - fixed_top
    top_set = set(top_fixed)
    tail_pool = [f for f in combined_ranked_feats if f not in top_set]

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
            Xtr=X_tr, ytr=y_tr, Xte=X_va, n_classes=n_classes,
            device=device, n_estimators=n_estimators, seed=seed + fold,
            logger=logger, oom_fallback=True,
        )
        oof[va_idx] = proba_va
        used_device_last, used_ne_last = used
        reslog.log(dataset=dataset, stage="base_fold_done", block=block_idx, fold=fold, gpu_index=gpu_index)

    proba_te, used, latency_ms = safe_fit_predict_proba_aligned(
        Xtr=Xtr, ytr=y_train_int, Xte=Xte, n_classes=n_classes,
        device=device, n_estimators=n_estimators, seed=seed + 999,
        logger=logger, oom_fallback=True, measure_latency=True,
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

        meta = LogisticRegression(max_iter=2000, solver="lbfgs")
        t_fit0 = time.time()
        meta.fit(Z_tr, y_train)
        meta_fit_sec = float(time.time() - t_fit0)

        t_inf0 = time.time()
        proba_te = _align_meta_proba(meta, meta.predict_proba(Z_te))
        meta_infer_sec = float(time.time() - t_inf0)

        proba_tr = _align_meta_proba(meta, meta.predict_proba(Z_tr))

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

        met_train = _compute_metrics(y_train, proba_tr, prefix="train_")
        met_test = _compute_metrics(y_test, proba_te, prefix="")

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

        df_partial = pd.DataFrame(rows_prev + out_metrics)
        df_partial = df_partial.sort_values(["dataset", "k"]).drop_duplicates(subset=["dataset", "k"], keep="last")
        df_partial.to_csv(resume_csv, index=False)

    t_stack_total = time.time() - t_stack_total0
    logger.info(f"[Stack] {dataset} total stacking time={t_stack_total:.1f}s")

    df_all = pd.DataFrame(rows_prev + out_metrics)
    df_all = df_all.sort_values(["dataset", "k"]).drop_duplicates(subset=["dataset", "k"], keep="last")
    return df_all


# =========================================================
# Paper Tables (3, 5, 6)
# =========================================================
def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sum_shap_elapsed_sec(out_dir: Path, dataset: str) -> float:
    meta_path = out_dir / "shap_global" / dataset / "global_shap_meta.json"
    if meta_path.exists():
        try:
            d = _read_json(meta_path)
            return float(d.get("elapsed_sec", float("nan")))
        except Exception:
            pass
    return float("nan")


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
    out_tables = out_dir / "paper_tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    metrics_csv = out_dir / "metrics_by_k.csv"
    if not metrics_csv.exists():
        raise FileNotFoundError(f"metrics_by_k.csv not found: {metrics_csv}")

    df = pd.read_csv(metrics_csv)

    # Table 3: F1 convergence
    df3 = df[df["dataset"].isin(datasets)].copy()
    if "train_f1_weighted" not in df3.columns:
        raise RuntimeError("train_f1_weighted column missing.")

    df3_long = df3[["dataset", "k", "train_f1_weighted", "f1_weighted"]].rename(
        columns={"train_f1_weighted": "train_f1_w", "f1_weighted": "test_f1_w"}
    )
    df3_long.to_csv(out_tables / "table3_f1_convergence_long.csv", index=False)

    ks = sorted(df3_long["k"].unique().tolist())
    wide = {"k": ks}
    for ds in datasets:
        sub = df3_long[df3_long["dataset"] == ds].set_index("k")
        wide[f"{ds}_train"] = [float(sub.loc[k, "train_f1_w"]) if k in sub.index else np.nan for k in ks]
        wide[f"{ds}_test"] = [float(sub.loc[k, "test_f1_w"]) if k in sub.index else np.nan for k in ks]

    wide_df = pd.DataFrame(wide)
    train_cols = [c for c in wide_df.columns if c.endswith("_train")]
    test_cols = [c for c in wide_df.columns if c.endswith("_test")]
    wide_df["Average_train"] = wide_df[train_cols].mean(axis=1)
    wide_df["Average_test"] = wide_df[test_cols].mean(axis=1)
    wide_df.to_csv(out_tables / "table3_f1_convergence_wide.csv", index=False)

    # Table 5: time breakdown
    rows5 = []
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        if (sub["k"] == k_time).any():
            row_k = sub[sub["k"] == k_time].iloc[0]
            k_used = int(k_time)
        else:
            row_k = sub.sort_values("k").iloc[-1]
            k_used = int(row_k["k"])
        n_total = int(row_k.get("n_train", 0)) + int(row_k.get("n_test", 0))
        t_anchor = _sum_shap_elapsed_sec(out_dir, ds)
        t_stack = _sum_base_elapsed_sec(out_dir, mode, ds, k_used)
        t_meta = float(row_k.get("stack_time_sec", np.nan))
        total_sec = (t_anchor if np.isfinite(t_anchor) else 0.0) + (t_stack if np.isfinite(t_stack) else 0.0) + (t_meta if np.isfinite(t_meta) else 0.0)
        rows5.append({
            "dataset": ds, "samples_total": n_total, "k": k_used,
            "anchor_shap_sec": t_anchor, "stack_base_sec": t_stack,
            "meta_stage_sec": t_meta,
            "total_time_min": float(total_sec / 60.0) if np.isfinite(total_sec) else np.nan,
        })
    df5 = pd.DataFrame(rows5)
    df5.to_csv(out_tables / f"table5_time_breakdown_k{k_time}.csv", index=False)

    # Table 6: latency
    rows6 = []
    for ds in datasets:
        sub = df[(df["dataset"] == ds) & (df["k"] == k_latency)]
        if sub.empty:
            sub = df[df["dataset"] == ds].sort_values("k").tail(1)
        if sub.empty:
            continue
        row_k = sub.iloc[0]
        k_used = int(row_k["k"])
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
        rows6.append({
            "dataset": ds, "k": k_used,
            "single_model_latency_ms": single_lat,
            "ensemble_latency_ms": float(ens_lat) if np.isfinite(ens_lat) else np.nan,
        })
    df6 = pd.DataFrame(rows6)
    df6.loc[len(df6)] = {
        "dataset": "Average", "k": k_latency,
        "single_model_latency_ms": df6["single_model_latency_ms"].mean(),
        "ensemble_latency_ms": df6["ensemble_latency_ms"].mean(),
    }
    df6.to_csv(out_tables / f"table6_latency_k{k_latency}.csv", index=False)

    if logger:
        logger.info(f"[PaperTables] saved: {out_tables}")


# =========================================================
# Main per dataset
# =========================================================
def run_one_dataset(args, dataset: str, logger: logging.Logger, reslog: ResourceCSVLogger):
    mode = "combined_top100_tail400"

    ds_metrics_csv = Path(args.out_dir) / "metrics_by_k_datasets" / f"{dataset}.csv"
    ds_metrics_csv.parent.mkdir(parents=True, exist_ok=True)

    if ds_metrics_csv.exists() and (not args.force_dataset):
        logger.info(f"[Skip] dataset metrics exists: {ds_metrics_csv} (use --force_dataset to recompute)")
        return pd.read_csv(ds_metrics_csv)

    # Load data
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

    # Load LR ranking
    rank_csv = Path(args.rank_dir) / f"{dataset}_ranked.csv"
    if not rank_csv.exists():
        raise FileNotFoundError(f"rank csv not found: {rank_csv}")

    df_rank = pd.read_csv(rank_csv)
    rank_feats_raw = df_rank["Feature"].astype(str).tolist()
    logger.info(f"[{dataset}] rank_csv={rank_csv} rows={len(rank_feats_raw)}")

    lr_ranked_feats = map_rank_features_to_xcols(rank_feats_raw, X.columns.tolist(), logger)
    if len(lr_ranked_feats) < args.block_size:
        raise RuntimeError(f"lr_ranked_feats too short: {len(lr_ranked_feats)} < {args.block_size}")

    # Check Gini results exist
    gini_csv = Path(args.gini_dir) / dataset / "gini" / "ranking_gini.csv"
    if not gini_csv.exists():
        raise FileNotFoundError(f"Gini ranking not found: {gini_csv}")
    logger.info(f"[{dataset}] gini_csv={gini_csv}")

    # Step 1: SHAP ranking on top 500 LR features
    top500_lr = lr_ranked_feats[:args.shap_top_n]
    shap_global_csv, shap_ranked_500 = compute_shap_ranking_top500(
        dataset=dataset,
        X_train=X_train,
        y_train_int=y_train_int,
        top500_feats=top500_lr,
        out_dir=Path(args.out_dir),
        shap_fit_max_samples=args.shap_fit_max_samples,
        shap_test_max_samples=args.shap_test_max_samples,
        device=args.device,
        n_estimators=int(args.shap_n_estimators),
        seed=args.seed,
        logger=logger,
        reslog=reslog,
        gpu_index=args.gpu_index,
        force=args.force_shap,
        shap_threads=args.shap_threads,
    )

    # Step 2-4: Build combined ranking
    combined_csv, combined_feats = build_combined_ranking(
        dataset=dataset,
        shap_ranked_feats=shap_ranked_500,
        gini_csv_path=gini_csv,
        lr_ranked_feats=lr_ranked_feats,
        x_cols=X.columns.tolist(),
        out_dir=Path(args.out_dir),
        logger=logger,
        force=args.force_shap,
    )

    # Step 5: Build blocks from combined ranking
    top_fixed = combined_feats[:args.fixed_top]
    top_fixed = [f for f in top_fixed if f in X.columns]
    if len(top_fixed) < args.fixed_top:
        raise RuntimeError(f"top_fixed mapped to X too short: {len(top_fixed)} < {args.fixed_top}")
    top_fixed = top_fixed[:args.fixed_top]

    blocks, dropped_tail = build_blocks_anchor_tail(
        top_fixed=top_fixed,
        combined_ranked_feats=combined_feats,
        block_size=args.block_size,
        fixed_top=args.fixed_top,
        logger=logger,
    )

    # Save block info
    blocks_dir = Path(args.out_dir) / "blocks" / dataset
    blocks_dir.mkdir(parents=True, exist_ok=True)
    with open(blocks_dir / "blocks_combined_top100_tail400.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": dataset,
            "mode": mode,
            "block_size": args.block_size,
            "fixed_top": args.fixed_top,
            "n_blocks": len(blocks),
            "dropped_tail_remainder": int(dropped_tail),
            "rank_csv": str(rank_csv),
            "gini_csv": str(gini_csv),
            "shap_global_csv": str(shap_global_csv),
            "combined_ranking_csv": str(combined_csv),
            "shap_top_n": int(args.shap_top_n),
            "top_fixed": top_fixed,
            "blocks": blocks,
        }, f, ensure_ascii=False, indent=2)

    # Base probs per block
    base_npz_paths = []
    for i, feats in enumerate(blocks, start=1):
        p = compute_base_probs_for_block(
            X_train=X_train, X_test=X_test,
            y_train_int=y_train_int, y_test_int=y_test_int,
            n_classes=n_classes, feats=feats,
            dataset=dataset, block_idx=i,
            out_dir=Path(args.out_dir), n_folds=args.n_folds,
            device=args.device, n_estimators=args.n_estimators,
            seed=args.seed, logger=logger, reslog=reslog,
            gpu_index=args.gpu_index, mode=mode,
        )
        base_npz_paths.append(p)
        if i % 5 == 0 or i == 1 or i == len(blocks):
            logger.info(f"[{dataset}] base probs cached: {i}/{len(blocks)}")

    # Stacking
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
    return df_metrics


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser(description="3-Tier Combined Ranking + TabPFN Stacking")

    # datasets
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--split_col", type=str, default="R1:F1")

    # LR ranked feature csv directory
    parser.add_argument("--rank_dir", type=str, required=True)

    # RF Gini ranking directory (from 03_20)
    parser.add_argument("--gini_dir", type=str, required=True,
                        help="Path to RF Gini results for this fold, e.g., .../03_20_rf_gini_importance/results/R1_F1")

    # output
    parser.add_argument("--out_dir", type=str, default=str(Config.RESULT_DIR / "combined_ranking_stacking"))

    # block config
    parser.add_argument("--block_size", type=int, default=500)
    parser.add_argument("--fixed_top", type=int, default=100)

    # TabPFN
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gpu_index", type=int, default=0)
    parser.add_argument("--n_estimators", type=int, default=32)
    parser.add_argument("--shap_n_estimators", type=int, default=8,
                        help="TabPFN n_estimators for SHAP stage only")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    # CPU/SHAP runtime limits
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--shap_threads", type=int, default=4)
    parser.add_argument("--torch_threads", type=int, default=1)

    # SHAP config
    parser.add_argument("--shap_top_n", type=int, default=500,
                        help="LR ranked top-N features for SHAP ranking (Tier 1)")
    parser.add_argument("--shap_fit_max_samples", type=int, default=1024)
    parser.add_argument("--shap_test_max_samples", "--shap_eval", type=int, default=100)
    parser.add_argument("--force_shap", action="store_true")
    parser.add_argument("--force_dataset", action="store_true")

    # paper tables
    parser.add_argument("--no_make_paper_tables", action="store_true", default=False)
    parser.add_argument("--paper_k_time", type=int, default=15)
    parser.add_argument("--paper_k_latency", type=int, default=15)

    args = parser.parse_args()

    Config.makedirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "run_combined_ranking_stacking.log"
    logger = build_logger(log_path)

    apply_cpu_limits(args.cpu_threads, args.torch_threads, logger)

    res_csv = out_dir / "stats" / "resource_samples.csv"
    reslog = ResourceCSVLogger(res_csv)

    logger.info(f"[Run] datasets={args.datasets}")
    logger.info(f"[Run] rank_dir={args.rank_dir}")
    logger.info(f"[Run] gini_dir={args.gini_dir}")
    logger.info(f"[Run] out_dir={args.out_dir}")
    logger.info(f"[Run] device={args.device} stack_n_estimators={args.n_estimators} shap_n_estimators={args.shap_n_estimators} n_folds={args.n_folds} seed={args.seed}")
    logger.info(f"[Run] shap_top_n={args.shap_top_n} block_size={args.block_size} fixed_top={args.fixed_top}")
    logger.info("=" * 80)

    all_rows = []
    with get_threadpool_context(args.cpu_threads):
        for ds in args.datasets:
            logger.info(f"[Start] {ds}")
            reslog.log(dataset=ds, stage="dataset_start", gpu_index=args.gpu_index)
            try:
                df_ds = run_one_dataset(args, ds, logger, reslog)
                all_rows.append(df_ds)
            except Exception as e:
                logger.error(f"[Error] {ds}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
            reslog.log(dataset=ds, stage="dataset_done", gpu_index=args.gpu_index)

    if len(all_rows) > 0:
        df_all = pd.concat(all_rows, ignore_index=True)
        metrics_csv = out_dir / "metrics_by_k.csv"
        df_all.to_csv(metrics_csv, index=False)
        logger.info(f"[Done] saved metrics: {metrics_csv}")

        if not args.no_make_paper_tables:
            try:
                make_paper_tables_3_5_6(
                    out_dir=out_dir,
                    datasets=args.datasets,
                    mode="combined_top100_tail400",
                    k_time=int(args.paper_k_time),
                    k_latency=int(args.paper_k_latency),
                    logger=logger,
                )
            except Exception as e:
                logger.warning(f"[PaperTables] failed: {e}")
    else:
        logger.warning("[Done] no datasets completed successfully.")


if __name__ == "__main__":
    main()
