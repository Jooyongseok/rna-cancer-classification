# -*- coding: utf-8 -*-
"""
paper2_ranked_stacking_lr_only.py

목적
- SHAP 연산 없이, Logistic Regression(LR) 피처 중요도 순위를 그대로 사용하여 스태킹을 수행하는 베이스라인 모델.
- LR ranked list에서 앞에서부터 500개씩 순차적으로 블록을 생성하고 TabPFN 스태킹 수행.
- 블록별 TabPFN base 확률(OOF + test) 생성 및 캐싱
- k=1..K 스태킹(LogisticRegression) 평가 지표 저장 + ROC npz 저장
- 블록/스태킹 단계별 시간 및 CPU/GPU 사용량 스냅샷을 CSV로 기록
- 중간 중단 대비: base_npz 블록별, stacking k별 체크포인트 파일을 이용해 재시작 가능

블록 생성 규칙
- LR ranked list를 block_size(기본 500) 단위로 순차 분할 (M1=1~500, M2=501~1000 ...)
- block_size로 나누어 떨어지지 않는 나머지(tail remainder)는 버림.
"""

import os
# ---------------------------------------------------------
# Runtime safety defaults
# ---------------------------------------------------------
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

def apply_cpu_limits(cpu_threads: int, torch_threads: int, logger: Optional[logging.Logger] = None) -> None:
    cpu_threads = max(1, int(cpu_threads))
    torch_threads = max(1, int(torch_threads))
    for k in [
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"
    ]:
        os.environ[k] = str(cpu_threads)
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

    import torch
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

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, log_loss,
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
# Utils: feature id mapping
# =========================================================
_ID_RANK_UNDERSCORE = re.compile(r"_(\d+)_$")
_ID_COLON_DIGITS = re.compile(r":(\d+):$")

def extract_rank_id(s: str) -> Optional[str]:
    s = str(s)
    m = _ID_COLON_DIGITS.search(s)
    if m: return m.group(1)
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
        if cid is None: continue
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

        if col in seen: continue
        seen.add(col)
        mapped.append(col)

    logger.info(f"[FeatureMap] missing dropped: {missing} / {len(rank_feats)}")
    logger.info(f"[FeatureMap] mapped kept: {len(mapped)}")
    return mapped

def split_train_test_by_cv(X, y, cv_df, split_col, logger):
    if split_col not in cv_df.columns:
        raise KeyError(f"split_col not found in cv_df: {split_col}")
    mask_train = (cv_df[split_col].values == 0)
    mask_test = (cv_df[split_col].values == 1)

    X_train, X_test = X.loc[mask_train], X.loc[mask_test]
    y_train, y_test = y.loc[mask_train], y.loc[mask_test]

    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError("Empty train or test split.")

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

def get_gpu_snapshot(gpu_index: int = 3) -> Dict[str, Any]:
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        return {
            "gpu_util_pct": float(util.gpu),
            "gpu_mem_util_pct": float(util.memory),
            "gpu_mem_used_mb": float(mem.used) / (1024 * 1024),
            "gpu_mem_total_mb": float(mem.total) / (1024 * 1024),
        }
    except Exception:
        pass
    return {}

def get_cpu_snapshot() -> Dict[str, Any]:
    psutil = _safe_import_psutil()
    if psutil is None: return {}
    try:
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        return {
            "cpu_percent": float(psutil.cpu_percent(interval=None)),
            "rss_mb": float(mem.rss) / (1024 * 1024),
            "vms_mb": float(mem.vms) / (1024 * 1024),
        }
    except Exception:
        return {}

class ResourceCSVLogger:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_done = self.csv_path.exists()
        self._fieldnames = [
            "ts", "dataset", "stage", "block", "fold", "k", "cpu_percent", "rss_mb",
            "vms_mb", "gpu_util_pct", "gpu_mem_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb", "note",
        ]
        if not self._init_done:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()
            self._init_done = True

    def log(self, dataset: str, stage: str, block: Optional[int] = None, fold: Optional[int] = None, k: Optional[int] = None, gpu_index: int = 0, note: str = ""):
        row = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "dataset": dataset, "stage": stage,
            "block": "" if block is None else int(block),
            "fold": "" if fold is None else int(fold),
            "k": "" if k is None else int(k),
            "note": note,
        }
        row.update(get_cpu_snapshot())
        row.update(get_gpu_snapshot(gpu_index=gpu_index))
        for k2 in self._fieldnames:
            if k2 not in row: row[k2] = ""
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._fieldnames).writerow(row)

# =========================================================
# TabPFN Wrapper
# =========================================================
def make_tabpfn(device: str, n_estimators: int, seed: int):
    try:
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, device=device, n_estimators=n_estimators, random_state=seed
        )
    except TypeError:
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2)
        try:
            clf.set_params(device=device, n_estimators=n_estimators, random_state=seed)
        except Exception:
            pass
        return clf

def safe_fit_tabpfn(Xtr, ytr, device, n_estimators, seed, logger, oom_fallback=True):
    tries = [(device, n_estimators)]
    if oom_fallback:
        for ne in [16, 8, 4]:
            if n_estimators > ne: tries.append((device, ne))
        if device.startswith("cuda"):
            tries.append(("cpu", min(n_estimators, 4)))

    last_err = None
    for dev, ne in tries:
        try:
            if dev.startswith("cuda"): torch.cuda.empty_cache()
            clf = make_tabpfn(dev, ne, seed)
            clf.fit(Xtr, ytr)
            return clf, (dev, ne)
        except torch.OutOfMemoryError as e:
            last_err = e
            logger.warning(f"[TabPFN] OOM on {dev} n_estimators={ne}. retry...")
            if dev.startswith("cuda"): torch.cuda.empty_cache()
            continue
        except Exception as e:
            last_err = e
            logger.warning(f"[TabPFN] failed on {dev} n_estimators={ne}: {e}")
            continue
    raise RuntimeError(f"TabPFN fit failed after retries. last_err={last_err}")

def predict_proba_aligned(clf, Xte, n_classes):
    proba = clf.predict_proba(Xte).astype(np.float32)
    classes = getattr(clf, "classes_", None)
    if classes is None: return proba
    classes = np.array(classes, dtype=np.int64)
    if proba.shape[1] == n_classes and len(classes) == n_classes:
        return proba
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    for j, c in enumerate(classes.tolist()):
        if 0 <= int(c) < n_classes:
            out[:, int(c)] = proba[:, j]
    return out

def measure_single_sample_latency_ms(clf, X_one, n_classes, device, warmup=2, repeats=10) -> float:
    def sync():
        if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    for _ in range(max(0, warmup)):
        sync()
        _ = predict_proba_aligned(clf, X_one, n_classes)
        sync()
    sync()
    t0 = time.perf_counter()
    for _ in range(max(1, repeats)):
        _ = predict_proba_aligned(clf, X_one, n_classes)
    sync()
    dt = time.perf_counter() - t0
    return float(dt * 1000.0 / max(1, repeats))

def safe_fit_predict_proba_aligned(Xtr, ytr, Xte, n_classes, device, n_estimators, seed, logger, oom_fallback=True, measure_latency=False):
    clf, used = safe_fit_tabpfn(Xtr, ytr, device, n_estimators, seed, logger, oom_fallback)
    latency_ms = None
    if measure_latency and Xte.shape[0] > 0:
        try:
            latency_ms = measure_single_sample_latency_ms(clf, Xte[:1].astype(np.float32), n_classes, used[0])
        except Exception as e:
            logger.warning(f"[Latency] measure failed: {e}")
    proba_full = predict_proba_aligned(clf, Xte, n_classes)
    return proba_full, used, latency_ms

# =========================================================
# Build blocks: LR Sequential
# =========================================================
def build_blocks_lr_only(lr_ranked_feats: List[str], block_size: int, logger: logging.Logger):
    """
    LR 순위 리스트를 block_size 단위로 순차 분할합니다.
    """
    n_blocks = len(lr_ranked_feats) // block_size
    used = n_blocks * block_size
    dropped = len(lr_ranked_feats) - used

    blocks = []
    for i in range(n_blocks):
        st = i * block_size
        ed = st + block_size
        blocks.append(lr_ranked_feats[st:ed])

    logger.info(f"[Blocks] LR Sequential mode. block_size={block_size} blocks={len(blocks)} dropped_tail_remainder={dropped}")
    return blocks, dropped

# =========================================================
# Base probs per block (OOF) with caching
# =========================================================
def compute_base_probs_for_block(X_train, X_test, y_train_int, y_test_int, n_classes, feats, dataset, block_idx, out_dir, n_folds, device, n_estimators, seed, logger, reslog, gpu_index, mode):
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
        logger.info(f"[CV] n_folds adjusted: requested={n_folds} used={n_splits}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros((Xtr.shape[0], n_classes), dtype=np.float32)

    t0 = time.time()
    reslog.log(dataset=dataset, stage="base_block_start", block=block_idx, gpu_index=gpu_index)

    used_device_last, used_ne_last = device, n_estimators
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xtr, y_train_int), start=1):
        X_tr, y_tr, X_va = Xtr[tr_idx], y_train_int[tr_idx], Xtr[va_idx]
        proba_va, used, _ = safe_fit_predict_proba_aligned(
            Xtr=X_tr, ytr=y_tr, Xte=X_va, n_classes=n_classes, device=device,
            n_estimators=n_estimators, seed=seed + fold, logger=logger, oom_fallback=True
        )
        oof[va_idx] = proba_va
        used_device_last, used_ne_last = used
        reslog.log(dataset=dataset, stage="base_fold_done", block=block_idx, fold=fold, gpu_index=gpu_index)

    proba_te, used, latency_ms = safe_fit_predict_proba_aligned(
        Xtr=Xtr, ytr=y_train_int, Xte=Xte, n_classes=n_classes, device=device,
        n_estimators=n_estimators, seed=seed + 999, logger=logger, oom_fallback=True, measure_latency=True
    )
    used_device_last, used_ne_last = used
    latency_ms_val = float(latency_ms) if (latency_ms is not None) else float('nan')

    elapsed = time.time() - t0
    logger.info(f"[BaseProb] {dataset} {mode} M{block_idx:03d} done. time={elapsed:.1f}s saved={npz_path}")

    np.savez_compressed(
        npz_path, train_prob=oof, test_prob=proba_te, y_train=y_train_int, y_test=y_test_int,
        n_classes=n_classes, used_device=str(used_device_last), used_n_estimators=used_ne_last,
        latency_ms_per_sample=latency_ms_val, elapsed_sec=elapsed
    )
    reslog.log(dataset=dataset, stage="base_block_done", block=block_idx, gpu_index=gpu_index, note=f"sec={elapsed:.1f}")
    return npz_path

# =========================================================
# Stacking (k=1..K)
# =========================================================
def load_base_npz(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    return {
        "train_prob": d["train_prob"], "test_prob": d["test_prob"], "y_train": d["y_train"], "y_test": d["y_test"],
        "n_classes": int(d["n_classes"]), "used_device": str(d.get("used_device", "")),
        "used_n_estimators": int(d.get("used_n_estimators", -1)), "elapsed_sec": float(d.get("elapsed_sec", np.nan))
    }

def run_stacking_for_dataset(dataset, base_npz_paths, out_dir, block_size, logger, reslog, mode, resume_csv):
    roc_dir = out_dir / "roc_npz" / mode / dataset
    roc_dir.mkdir(parents=True, exist_ok=True)

    blocks_data = [load_base_npz(p) for p in base_npz_paths]
    y_train, y_test, n_classes = blocks_data[0]["y_train"], blocks_data[0]["y_test"], blocks_data[0]["n_classes"]

    done_k, rows_prev = set(), []
    if resume_csv.exists():
        try:
            df_prev = pd.read_csv(resume_csv)
            if "train_f1_weighted" in getattr(df_prev, "columns", []):
                done_k = set(df_prev["k"].astype(int).tolist())
                rows_prev = df_prev.to_dict("records")
            logger.info(f"[Stack] resume from {resume_csv} done_k={len(done_k)}")
        except Exception:
            pass

    out_metrics = []
    t_stack_total0 = time.time()

    def _align_meta(meta, proba):
        if proba.shape[1] == n_classes: return proba
        full = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
        cls = np.array(getattr(meta, "classes_", []), dtype=np.int64)
        for j, c in enumerate(cls):
            if 0 <= int(c) < n_classes and j < proba.shape[1]: full[:, int(c)] = proba[:, j]
        return full

    def _metrics(y_true, proba, prefix=""):
        pred = np.argmax(proba, axis=1)
        out = {
            f"{prefix}accuracy": float(accuracy_score(y_true, pred)),
            f"{prefix}precision_weighted": float(precision_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}recall_weighted": float(recall_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
            f"{prefix}balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        }
        try: out[f"{prefix}auroc_weighted_ovr"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted"))
        except: out[f"{prefix}auroc_weighted_ovr"] = np.nan
        try: out[f"{prefix}logloss"] = float(log_loss(y_true, proba, labels=np.arange(n_classes)))
        except: out[f"{prefix}logloss"] = np.nan
        return out

    for k in range(1, len(blocks_data) + 1):
        roc_path = roc_dir / f"k{k:03d}.npz"
        if (k in done_k) and roc_path.exists(): continue

        reslog.log(dataset=dataset, stage="stack_k_start", k=k)
        t0 = time.time()

        Z_tr = np.concatenate([blocks_data[i]["train_prob"] for i in range(k)], axis=1)
        Z_te = np.concatenate([blocks_data[i]["test_prob"] for i in range(k)], axis=1)

        meta = LogisticRegression(max_iter=2000, solver="lbfgs")
        t_fit0 = time.time()
        meta.fit(Z_tr, y_train)
        meta_fit_sec = float(time.time() - t_fit0)

        t_inf0 = time.time()
        proba_te = _align_meta(meta, meta.predict_proba(Z_te))
        meta_infer_sec = float(time.time() - t_inf0)
        proba_tr = _align_meta(meta, meta.predict_proba(Z_tr))

        met_train = _metrics(y_train, proba_tr, prefix="train_")
        met_test = _metrics(y_test, proba_te, prefix="")

        np.savez_compressed(roc_path, y_true=y_test, y_proba=proba_te, class_names=np.array([str(i) for i in range(n_classes)]))

        elapsed_k = float(time.time() - t0)
        row = {
            "dataset": dataset, "mode": mode, "k": k, "block_size": block_size,
            "n_classes": n_classes, "n_train": len(y_train), "n_test": len(y_test),
            "meta_fit_sec": meta_fit_sec, "meta_infer_sec": meta_infer_sec,
            "stack_time_sec": elapsed_k, "roc_npz": str(roc_path)
        }
        row.update(met_train)
        row.update(met_test)
        out_metrics.append(row)

        reslog.log(dataset=dataset, stage="stack_k_done", k=k, note=f"sec={elapsed_k:.2f}")
        if k % 5 == 0 or k == 1 or k == len(blocks_data):
            logger.info(f"[Stack] {dataset} {mode} k={k}/{len(blocks_data)} time={elapsed_k:.2f}s")

        df_partial = pd.DataFrame(rows_prev + out_metrics).drop_duplicates(subset=["dataset", "k"], keep="last")
        df_partial.to_csv(resume_csv, index=False)

    logger.info(f"[Stack] {dataset} total stacking time={time.time() - t_stack_total0:.1f}s")
    return pd.DataFrame(rows_prev + out_metrics).drop_duplicates(subset=["dataset", "k"], keep="last")

# =========================================================
# Main per dataset
# =========================================================
def run_one_dataset(args, dataset, logger, reslog):
    mode = "lr_only_stacking"
    ds_metrics_csv = Path(args.out_dir) / "metrics_by_k_datasets" / f"{dataset}.csv"
    ds_metrics_csv.parent.mkdir(parents=True, exist_ok=True)

    if ds_metrics_csv.exists() and not args.force_dataset:
        logger.info(f"[Skip] dataset metrics exists: {ds_metrics_csv}")
        return pd.read_csv(ds_metrics_csv)

    loader = DataLoader(dataset)
    X, y, cv_df = loader.load_data()
    X_train, X_test, y_train, y_test = split_train_test_by_cv(X, y, cv_df, args.split_col, logger)

    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train.astype(str)).astype(np.int64)
    y_test_int = le.transform(y_test.astype(str)).astype(np.int64)
    n_classes = len(le.classes_)

    rank_csv = Path(args.rank_dir) / f"{dataset}_ranked.csv"
    df_rank = pd.read_csv(rank_csv)
    rank_feats_raw = df_rank["Feature"].astype(str).tolist()

    lr_ranked_feats = map_rank_features_to_xcols(rank_feats_raw, X.columns.tolist(), logger)

    # --- SHAP 없이 순차 분할로 블록 조립 ---
    blocks, dropped_tail = build_blocks_lr_only(lr_ranked_feats, args.block_size, logger)

    blocks_dir = Path(args.out_dir) / "blocks" / dataset
    blocks_dir.mkdir(parents=True, exist_ok=True)
    with open(blocks_dir / "blocks_lr_sequential.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": dataset, "mode": mode, "block_size": args.block_size,
            "n_blocks": len(blocks), "dropped_tail_remainder": dropped_tail,
            "rank_csv": str(rank_csv), "blocks": blocks,
        }, f, ensure_ascii=False, indent=2)

    # --- base probs per block ---
    base_npz_paths = []
    for i, feats in enumerate(blocks, start=1):
        p = compute_base_probs_for_block(
            X_train, X_test, y_train_int, y_test_int, n_classes, feats, dataset, i,
            Path(args.out_dir), args.n_folds, args.device, args.n_estimators, args.seed,
            logger, reslog, args.gpu_index, mode
        )
        base_npz_paths.append(p)

    # --- stacking ---
    df_metrics = run_stacking_for_dataset(
        dataset, base_npz_paths, Path(args.out_dir), args.block_size, logger, reslog, mode, ds_metrics_csv
    )
    df_metrics.to_csv(ds_metrics_csv, index=False)
    logger.info(f"[Done] {dataset} saved dataset metrics: {ds_metrics_csv}")
    return df_metrics

def make_paper_tables(out_dir: Path, datasets: List[str], mode: str, k_time: int, logger: logging.Logger):
    out_tables = out_dir / "paper_tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    metrics_csv = out_dir / "metrics_by_k.csv"
    if not metrics_csv.exists(): return
    df = pd.read_csv(metrics_csv)
    
    # Table 3 (Convergence)
    df3_long = df[df["dataset"].isin(datasets)][["dataset", "k", "train_f1_weighted", "f1_weighted"]].rename(
        columns={"train_f1_weighted": "train_f1_w", "f1_weighted": "test_f1_w"}
    )
    df3_long.to_csv(out_tables / "table3_f1_convergence_long.csv", index=False)

    # Table 5 (Time Breakdown - SHAP time is fixed to 0.0 for LR-only baseline)
    rows5 = []
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        if sub.empty: continue
        row_k = sub[sub["k"] == k_time].iloc[0] if (sub["k"] == k_time).any() else sub.sort_values("k").iloc[-1]
        k_used = int(row_k["k"])
        
        t_stack = sum([float(np.load(p, allow_pickle=True).get("elapsed_sec", 0)) for p in (out_dir / "base_npz" / mode / ds).glob(f"M*.npz") if int(p.stem[1:]) <= k_used])
        t_meta = float(row_k.get("stack_time_sec", 0))
        
        rows5.append({
            "dataset": ds, "samples_total": int(row_k.get("n_train", 0)) + int(row_k.get("n_test", 0)),
            "k": k_used, "anchor_shap_sec": 0.0, "stack_base_sec": t_stack, "meta_stage_sec": t_meta,
            "total_time_min": (t_stack + t_meta) / 60.0
        })
    pd.DataFrame(rows5).to_csv(out_tables / f"table5_time_breakdown_k{k_time}.csv", index=False)
    logger.info(f"[PaperTables] saved: {out_tables}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--split_col", type=str, default="R1:F1")
    parser.add_argument("--rank_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=str(Config.RESULT_DIR / "stacking_lr_only"))
    parser.add_argument("--block_size", type=int, default=500)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--gpu_index", type=int, default=0)
    parser.add_argument("--n_estimators", type=int, default=32)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu_threads", type=int, default=4)
    parser.add_argument("--torch_threads", type=int, default=1)
    parser.add_argument("--force_dataset", action="store_true")
    parser.add_argument("--paper_k_time", type=int, default=15)
    args = parser.parse_args()

    Config.makedirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = build_logger(out_dir / "run_lr_only_stacking.log")
    apply_cpu_limits(args.cpu_threads, args.torch_threads, logger)
    reslog = ResourceCSVLogger(out_dir / "stats" / "resource_samples.csv")

    logger.info(f"[Run] LR-Only Stacking Baseline Mode")
    
    all_rows = []
    with get_threadpool_context(args.cpu_threads):
        for ds in args.datasets:
            logger.info(f"[Start] {ds}")
            all_rows.append(run_one_dataset(args, ds, logger, reslog))

    df_all = pd.concat(all_rows, ignore_index=True)
    df_all.to_csv(out_dir / "metrics_by_k.csv", index=False)
    make_paper_tables(out_dir, args.datasets, "lr_only_stacking", args.paper_k_time, logger)

if __name__ == "__main__":
    main()