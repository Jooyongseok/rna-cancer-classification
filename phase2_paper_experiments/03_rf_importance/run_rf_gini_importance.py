# -*- coding: utf-8 -*-
"""
run_rf_gini_importance.py

Random Forest (n_estimators=2000) 기반 피처 중요도 실험 (Gini Only)
- Gini Importance (논문 Stage 1-2 기본) → results/{dataset}/gini/ 에 저장
- Permutation Importance 제외됨
- 모든 단계별 소요 시간 상세 기록 → results/{dataset}/timing/ 에 저장
- 8개 암종 지원 (CLI에서 --datasets 로 지정)

실행 예시:
  python run_rf_gini_importance.py --datasets BRCA
  python run_rf_gini_importance.py --datasets BRCA BLCA HNSC LUAD LUSC SKCM THCA KIRCKICH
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

import argparse
import time
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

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

    try:
        import torch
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, log_loss,
)

from config import Config
from data_loader import load_dataset, load_lr_ranked_features


def build_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def run_one_dataset(
    dataset: str,
    args,
    logger: logging.Logger,
):
    # 하위 디렉토리 구조
    base_dir = Path(args.out_dir) / dataset
    done_marker = base_dir / "meta.json"

    # resume: meta.json이 있으면 이미 완료된 dataset → skip
    if done_marker.exists() and not getattr(args, 'force', False):
        logger.info(f"[{dataset}] Already done (meta.json exists). Skipping. Use --force to rerun.")
        return

    gini_dir = base_dir / "gini"
    time_dir = base_dir / "timing"
    for d in [gini_dir, time_dir]:
        d.mkdir(parents=True, exist_ok=True)

    timing = {}

    # ══════════════════════════════════════════
    # 1. 데이터 로드
    # ══════════════════════════════════════════
    t_load_start = time.time()
    logger.info(f"[{dataset}] Loading data...")
    X_train, X_test, y_train, y_test = load_dataset(dataset, split_col=args.split_col)

    lr_feats = load_lr_ranked_features(dataset, X_train.columns.tolist(), args.rank_dir, topn=args.topn_features)
    logger.info(f"[{dataset}] Using {len(lr_feats)} features from LR ranking in {args.rank_dir}")

    X_train_sel = X_train[lr_feats].values.astype(np.float32)
    X_test_sel = X_test[lr_feats].values.astype(np.float32)

    le = LabelEncoder()
    y_train_int = le.fit_transform(y_train.astype(str))
    y_test_int = le.transform(y_test.astype(str))
    n_classes = len(le.classes_)
    timing["data_load_sec"] = time.time() - t_load_start
    logger.info(f"[{dataset}] classes={n_classes}, train={X_train_sel.shape}, test={X_test_sel.shape}, "
                f"data_load={timing['data_load_sec']:.2f}s")

    # ══════════════════════════════════════════
    # 2. Random Forest 학습
    # ══════════════════════════════════════════
    logger.info(f"[{dataset}] Training RandomForest (n_estimators={args.n_estimators})...")
    t_rf_start = time.time()
    rf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        max_features="sqrt",
    )
    rf.fit(X_train_sel, y_train_int)
    timing["rf_train_sec"] = time.time() - t_rf_start
    logger.info(f"[{dataset}] RF trained in {timing['rf_train_sec']:.2f}s")

    # 평가 (03_05 script metric 체계와 동일)
    t_eval_start = time.time()
    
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

    proba_tr = rf.predict_proba(X_train_sel)
    proba_te = rf.predict_proba(X_test_sel)
    
    met_train = _metrics(y_train_int, proba_tr, prefix="train_")
    met_test = _metrics(y_test_int, proba_te, prefix="test_")
    
    timing["rf_eval_sec"] = time.time() - t_eval_start
    logger.info(f"[{dataset}] train_acc={met_train['train_accuracy']:.4f}, test_acc={met_test['test_accuracy']:.4f}, test_f1_w={met_test['test_f1_weighted']:.4f}")

    # ══════════════════════════════════════════
    # 3. Gini Importance 랭킹 → gini/ 에 저장
    # ══════════════════════════════════════════
    t_gini_start = time.time()
    gini_imp = rf.feature_importances_
    gini_order = np.argsort(-gini_imp)
    gini_ranked_feats = [lr_feats[j] for j in gini_order]
    gini_ranked_imp = gini_imp[gini_order]
    timing["gini_ranking_sec"] = time.time() - t_gini_start

    df_gini = pd.DataFrame({
        "Rank": np.arange(1, len(lr_feats) + 1),
        "Feature": gini_ranked_feats,
        "Gini_Importance": gini_ranked_imp,
    })
    gini_csv = gini_dir / "ranking_gini.csv"
    df_gini.to_csv(gini_csv, index=False)
    logger.info(f"[{dataset}] Gini ranking saved: {gini_csv} ({timing['gini_ranking_sec']:.4f}s)")
    logger.info(f"[{dataset}] Gini top5: {gini_ranked_feats[:5]}")

    # ══════════════════════════════════════════
    # 4. 전체 시간 요약 + 메타 정보
    # ══════════════════════════════════════════
    timing["total_sec"] = (
        timing["data_load_sec"]
        + timing["rf_train_sec"]
        + timing["rf_eval_sec"]
        + timing["gini_ranking_sec"]
    )
    timing["total_min"] = timing["total_sec"] / 60.0

    # 시간 요약 CSV → timing/ 에 저장
    df_timing = pd.DataFrame([{
        "dataset": dataset,
        "data_load_sec": timing["data_load_sec"],
        "rf_train_sec": timing["rf_train_sec"],
        "rf_eval_sec": timing["rf_eval_sec"],
        "gini_ranking_sec": timing["gini_ranking_sec"],
        "total_sec": timing["total_sec"],
        "total_min": timing["total_min"],
    }])
    df_timing.to_csv(time_dir / "timing_summary.csv", index=False)

    logger.info(f"[{dataset}] === Time Summary ===")
    for k, v in timing.items():
        logger.info(f"  {k}: {v:.4f}")

    # 메타 정보 → 루트에 저장
    meta = {
        "dataset": dataset,
        "n_estimators": args.n_estimators,
        "topn_features": len(lr_feats),
        "n_classes": n_classes,
        "class_names": le.classes_.tolist(),
        "train_samples": int(X_train_sel.shape[0]),
        "test_samples": int(X_test_sel.shape[0]),
        "total_features_in_data": int(X_train.shape[1]),
        "metrics_train": met_train,
        "metrics_test": met_test,
        "timing": timing,
        "seed": args.seed,
        "split_col": args.split_col,
        "rank_dir": args.rank_dir,
        "n_jobs": args.n_jobs,
        "timestamp": datetime.now().isoformat(),
        "gini_top10": gini_ranked_feats[:10],
        "output_dirs": {
            "gini": str(gini_dir),
            "timing": str(time_dir),
        },
    }
    with open(base_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"[{dataset}] Done! total={timing['total_min']:.2f}min")


def main():
    parser = argparse.ArgumentParser(description="RF Gini Feature Importance Extraction")
    parser.add_argument("--datasets", nargs="+", default=["BRCA"],
                        help="암종 리스트 (예: BRCA BLCA HNSC LUAD LUSC SKCM THCA KIRCKICH)")
    parser.add_argument("--split_col", type=str, default="R1:F1")
    parser.add_argument("--out_dir", type=str, default=str(Config.RESULT_DIR))
    parser.add_argument("--rank_dir", type=str, default=str(Config.RANK_DIR),
                        help="LR 피처 순위 디렉토리 경로")
    parser.add_argument("--topn_features", type=int, default=6000,
                        help="LR 랭킹에서 사용할 상위 피처 수")
    parser.add_argument("--n_estimators", type=int, default=2000,
                        help="RandomForest estimator 수")
    parser.add_argument("--n_jobs", type=int, default=4,
                        help="RF 학습 병렬 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="이미 완료된 dataset도 강제 재실행")
    parser.add_argument("--cpu_threads", type=int, default=4,
                        help="Num threads for linear algebra / general CPU parallelization")
    args = parser.parse_args()

    Config.makedirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = Config.LOG_DIR / "rf_gini_importance.log"
    logger = build_logger(log_path)
    
    # 03_05 스타일의 CPU thread limit 적용
    apply_cpu_limits(args.cpu_threads, 1, logger)

    logger.info("=" * 70)
    logger.info(f"[Config] datasets={args.datasets}")
    logger.info(f"[Config] n_estimators={args.n_estimators}, topn_features={args.topn_features}")
    logger.info(f"[Config] n_jobs={args.n_jobs}, seed={args.seed}, split_col={args.split_col}")
    logger.info(f"[Config] cpu_threads={args.cpu_threads}")
    logger.info("=" * 70)

    # 전체 데이터셋 시간 요약 모음
    all_timing_rows = []

    with get_threadpool_context(args.cpu_threads):
        for ds in args.datasets:
            logger.info(f"{'='*30} {ds} {'='*30}")
            try:
                run_one_dataset(ds, args, logger)
                ts_csv = Path(args.out_dir) / ds / "timing" / "timing_summary.csv"
                if ts_csv.exists():
                    all_timing_rows.append(pd.read_csv(ts_csv))
            except Exception as e:
                logger.error(f"[{ds}] FAILED: {e}", exc_info=True)

    # 전체 시간 요약 CSV
    if all_timing_rows:
        df_all_timing = pd.concat(all_timing_rows, ignore_index=True)
        df_all_timing.to_csv(out_dir / "timing_all_datasets.csv", index=False)
        logger.info(f"[Summary] All dataset timings saved: {out_dir / 'timing_all_datasets.csv'}")


if __name__ == "__main__":
    main()
