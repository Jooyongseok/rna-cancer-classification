# -*- coding: utf-8 -*-
"""
run_rf_perm_importance.py

Random Forest (n_estimators=2000) 기반 피처 중요도 실험
- Gini Importance (논문 Stage 1-2 기본) → results/{dataset}/gini/ 에 저장
- Permutation Importance 50회 반복, 5회마다 중간 랭킹 → results/{dataset}/perm/ 에 저장
- 5회 주기별 상위 N 피처 간 IoU(Jaccard Index) 비교 (논문 Table 8, 13 대응)
- Gini vs Perm 비교 IoU → results/{dataset}/comparison/ 에 저장
- 모든 단계별 소요 시간 상세 기록 (논문 Table 9 대응) → results/{dataset}/timing/ 에 저장
- 8개 암종 지원 (CLI에서 --datasets 로 지정)

실행 예시:
  python run_rf_perm_importance.py --datasets BRCA
  python run_rf_perm_importance.py --datasets BRCA BLCA HNSC LUAD LUSC SKCM THCA KIRCKICH
"""

import argparse
import time
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict

import gc
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, log_loss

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


def compute_iou(rank_a: List[str], rank_b: List[str], topk: int) -> dict:
    """두 랭킹의 상위 topk 피처 간 IoU (Jaccard Index) 계산."""
    set_a = set(rank_a[:topk])
    set_b = set(rank_b[:topk])
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return {
        "topk": topk,
        "intersection": intersection,
        "union": union,
        "iou": intersection / union if union > 0 else 0.0,
    }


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
        return None

    gini_dir = base_dir / "gini"
    perm_dir = base_dir / "perm"
    comp_dir = base_dir / "comparison"
    time_dir = base_dir / "timing"
    for d in [gini_dir, perm_dir, comp_dir, time_dir]:
        d.mkdir(parents=True, exist_ok=True)

    timing = {}

    # ══════════════════════════════════════════
    # 1. 데이터 로드
    # ══════════════════════════════════════════
    t_load_start = time.time()
    logger.info(f"[{dataset}] Loading data...")
    X_train, X_test, y_train, y_test = load_dataset(dataset, split_col=args.split_col)

    lr_feats = load_lr_ranked_features(dataset, X_train.columns.tolist(), topn=args.topn_features)
    logger.info(f"[{dataset}] Using {len(lr_feats)} features from LR ranking")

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

    # 평가
    t_eval_start = time.time()
    train_acc = rf.score(X_train_sel, y_train_int)
    test_acc = rf.score(X_test_sel, y_test_int)
    y_pred_test = rf.predict(X_test_sel)
    test_f1 = f1_score(y_test_int, y_pred_test, average="weighted")
    timing["rf_eval_sec"] = time.time() - t_eval_start
    logger.info(f"[{dataset}] train_acc={train_acc:.4f}, test_acc={test_acc:.4f}, test_f1_w={test_f1:.4f}")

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
    # 4. Permutation Importance 반복 → perm/ 에 저장
    # ══════════════════════════════════════════
    n_total = args.n_repeats
    period = args.record_period

    all_importances = np.zeros((n_total, len(lr_feats)), dtype=np.float64)
    iter_times = []

    period_rankings: Dict[str, List[str]] = {}

    logger.info(f"[{dataset}] Running permutation importance: {n_total} repeats, record every {period}...")

    # baseline log_loss 계산 (셔플 전 기준)
    baseline_proba = rf.predict_proba(X_train_sel)
    baseline_loss = log_loss(y_train_int, baseline_proba, labels=np.arange(n_classes))
    logger.info(f"[{dataset}] baseline_log_loss={baseline_loss:.6f}")

    n_features = len(lr_feats)
    t_perm_total_start = time.time()

    for i in range(1, n_total + 1):
        t_iter_start = time.time()
        rng = np.random.RandomState(args.seed + i)
        importances = np.zeros(n_features, dtype=np.float64)

        for j in range(n_features):
            col_orig = X_train_sel[:, j].copy()
            rng.shuffle(X_train_sel[:, j])
            shuffled_proba = rf.predict_proba(X_train_sel)
            shuffled_loss = log_loss(y_train_int, shuffled_proba, labels=np.arange(n_classes))
            importances[j] = shuffled_loss - baseline_loss
            X_train_sel[:, j] = col_orig

        all_importances[i - 1] = importances
        gc.collect()

        iter_elapsed = time.time() - t_iter_start
        cumulative_elapsed = time.time() - t_perm_total_start
        iter_times.append({
            "iteration": i,
            "iter_time_sec": round(iter_elapsed, 4),
            "cumulative_time_sec": round(cumulative_elapsed, 4),
        })

        if i % period == 0 or i == n_total:
            mean_imp = all_importances[:i].mean(axis=0)
            std_imp = all_importances[:i].std(axis=0)

            order = np.argsort(-mean_imp)
            ranked_feats = [lr_feats[j] for j in order]
            ranked_imp = mean_imp[order]
            ranked_std = std_imp[order]

            period_label = f"iter_{i:03d}"
            period_rankings[period_label] = ranked_feats

            df_rank = pd.DataFrame({
                "Rank": np.arange(1, len(lr_feats) + 1),
                "Feature": ranked_feats,
                "PermImportance_Mean": ranked_imp,
                "PermImportance_Std": ranked_std,
                "N_Repeats_Accumulated": i,
            })
            csv_path = perm_dir / f"ranking_perm_{period_label}.csv"
            df_rank.to_csv(csv_path, index=False)

            logger.info(
                f"[{dataset}] perm iter={i}/{n_total} "
                f"iter_time={iter_elapsed:.2f}s cumul={cumulative_elapsed:.1f}s "
                f"top3={ranked_feats[:3]} "
                f"saved={csv_path.name}"
            )

    timing["perm_total_sec"] = time.time() - t_perm_total_start
    timing["perm_mean_per_iter_sec"] = timing["perm_total_sec"] / n_total

    # iter별 시간 CSV → timing/ 에 저장
    df_iter_times = pd.DataFrame(iter_times)
    df_iter_times.to_csv(time_dir / "timing_per_iteration.csv", index=False)
    logger.info(f"[{dataset}] Per-iteration timing saved ({n_total} rows)")

    # ══════════════════════════════════════════
    # 5. Gini vs Permutation 비교 (IoU) → comparison/ 에 저장
    # ══════════════════════════════════════════
    logger.info(f"[{dataset}] === Gini vs Permutation (final) IoU ===")
    last_label = sorted(period_rankings.keys())[-1]
    perm_final_ranking = period_rankings[last_label]

    topk_list = [100, 500, 1000, 2000, 3000, 6000]
    gini_vs_perm_rows = []
    for topk in topk_list:
        if topk > len(lr_feats):
            continue
        iou = compute_iou(gini_ranked_feats, perm_final_ranking, topk)
        gini_vs_perm_rows.append({
            "comparison": "gini_vs_perm_final",
            "topk": topk,
            **iou,
        })
        logger.info(f"  top{topk}: IoU={iou['iou']:.4f} ({iou['intersection']}/{iou['union']})")

    pd.DataFrame(gini_vs_perm_rows).to_csv(comp_dir / "gini_vs_perm_iou.csv", index=False)

    # ══════════════════════════════════════════
    # 6. 주기별 IoU 분석 (Permutation) → perm/ 에 저장
    # ══════════════════════════════════════════
    logger.info(f"[{dataset}] Computing IoU between periods...")

    period_labels = sorted(period_rankings.keys())
    iou_rows = []

    for idx_a in range(len(period_labels)):
        for idx_b in range(idx_a + 1, len(period_labels)):
            label_a = period_labels[idx_a]
            label_b = period_labels[idx_b]
            rank_a = period_rankings[label_a]
            rank_b = period_rankings[label_b]

            for topk in topk_list:
                if topk > len(lr_feats):
                    continue
                iou = compute_iou(rank_a, rank_b, topk)
                iou_rows.append({
                    "period_a": label_a,
                    "period_b": label_b,
                    "topk": topk,
                    "intersection": iou["intersection"],
                    "union": iou["union"],
                    "iou": iou["iou"],
                })

    df_iou = pd.DataFrame(iou_rows)
    df_iou.to_csv(perm_dir / "iou_between_periods.csv", index=False)
    logger.info(f"[{dataset}] Perm IoU analysis saved")

    # ── 연속 주기 간 IoU 요약 ──
    logger.info(f"[{dataset}] === Consecutive Period IoU Summary ===")
    for idx in range(len(period_labels) - 1):
        label_a = period_labels[idx]
        label_b = period_labels[idx + 1]
        rank_a = period_rankings[label_a]
        rank_b = period_rankings[label_b]
        for topk in topk_list:
            if topk > len(lr_feats):
                continue
            iou = compute_iou(rank_a, rank_b, topk)
            logger.info(
                f"  {label_a} vs {label_b} | top{topk}: "
                f"IoU={iou['iou']:.4f} ({iou['intersection']}/{iou['union']})"
            )

    # ── 초반 vs 최종 비교 ──
    first_label = period_labels[0]
    logger.info(f"[{dataset}] === First ({first_label}) vs Last ({last_label}) IoU ===")
    for topk in topk_list:
        if topk > len(lr_feats):
            continue
        iou = compute_iou(
            period_rankings[first_label],
            period_rankings[last_label],
            topk,
        )
        logger.info(
            f"  top{topk}: IoU={iou['iou']:.4f} ({iou['intersection']}/{iou['union']})"
        )

    # ══════════════════════════════════════════
    # 7. 전체 시간 요약 + 메타 정보
    # ══════════════════════════════════════════
    timing["total_sec"] = (
        timing["data_load_sec"]
        + timing["rf_train_sec"]
        + timing["rf_eval_sec"]
        + timing["gini_ranking_sec"]
        + timing["perm_total_sec"]
    )
    timing["total_min"] = timing["total_sec"] / 60.0

    # 시간 요약 CSV → timing/ 에 저장
    df_timing = pd.DataFrame([{
        "dataset": dataset,
        "data_load_sec": timing["data_load_sec"],
        "rf_train_sec": timing["rf_train_sec"],
        "rf_eval_sec": timing["rf_eval_sec"],
        "gini_ranking_sec": timing["gini_ranking_sec"],
        "perm_total_sec": timing["perm_total_sec"],
        "perm_mean_per_iter_sec": timing["perm_mean_per_iter_sec"],
        "perm_n_repeats": n_total,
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
        "n_repeats": n_total,
        "record_period": period,
        "topn_features": len(lr_feats),
        "n_classes": n_classes,
        "class_names": le.classes_.tolist(),
        "train_samples": int(X_train_sel.shape[0]),
        "test_samples": int(X_test_sel.shape[0]),
        "total_features_in_data": int(X_train.shape[1]),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "test_f1_weighted": float(test_f1),
        "timing": timing,
        "seed": args.seed,
        "split_col": args.split_col,
        "n_jobs": args.n_jobs,
        "timestamp": datetime.now().isoformat(),
        "gini_top10": gini_ranked_feats[:10],
        "perm_final_top10": perm_final_ranking[:10],
        "output_dirs": {
            "gini": str(gini_dir),
            "perm": str(perm_dir),
            "comparison": str(comp_dir),
            "timing": str(time_dir),
        },
    }
    with open(base_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"[{dataset}] Done! total={timing['total_min']:.2f}min")
    return df_iou


def main():
    parser = argparse.ArgumentParser(description="RF Feature Importance Stability Analysis")
    parser.add_argument("--datasets", nargs="+", default=["BRCA"],
                        help="암종 리스트 (예: BRCA BLCA HNSC LUAD LUSC SKCM THCA KIRCKICH)")
    parser.add_argument("--split_col", type=str, default="R1:F1")
    parser.add_argument("--out_dir", type=str, default=str(Config.RESULT_DIR))
    parser.add_argument("--topn_features", type=int, default=6000,
                        help="LR 랭킹에서 사용할 상위 피처 수")
    parser.add_argument("--n_estimators", type=int, default=2000,
                        help="RandomForest estimator 수")
    parser.add_argument("--n_repeats", type=int, default=50,
                        help="Permutation importance 총 반복 횟수")
    parser.add_argument("--record_period", type=int, default=5,
                        help="몇 회마다 중간 결과를 기록할지")
    parser.add_argument("--n_jobs", type=int, default=4,
                        help="RF 및 permutation importance 병렬 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="이미 완료된 dataset도 강제 재실행")
    args = parser.parse_args()

    Config.makedirs()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = Config.LOG_DIR / "rf_perm_importance.log"
    logger = build_logger(log_path)

    logger.info("=" * 70)
    logger.info(f"[Config] datasets={args.datasets}")
    logger.info(f"[Config] n_estimators={args.n_estimators}, n_repeats={args.n_repeats}, "
                f"record_period={args.record_period}, topn_features={args.topn_features}")
    logger.info(f"[Config] n_jobs={args.n_jobs}, seed={args.seed}, split_col={args.split_col}")
    logger.info("=" * 70)

    # 전체 데이터셋 시간 요약 모음
    all_timing_rows = []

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
