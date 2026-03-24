import argparse
import gc
import time
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score
)

from config import Config
from data_loader import DataLoader
from model_utils2 import get_classifiers


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()

DATASET = args.dataset
RESUME  = args.resume

ROUND_NAME  = "R1"
METHOD_NAME = "ML"
ITER_NAME   = 1

RESULT_DIR  = Path("results_ml")
RESULT_DIR.mkdir(exist_ok=True)

METRIC_PATH = RESULT_DIR / f"Exp1_2_{DATASET}.csv"

# ✅ [추가] 건너뛸 모델 목록 - 제외하고 싶은 모델 이름을 여기에 추가
SKIP_MODELS = {"CatBoost", "GradientBoosting"}


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_done_keys():
    if not METRIC_PATH.exists():
        return set()
    df = pd.read_csv(METRIC_PATH)
    return set(zip(df["Fold"], df["Model"]))


def main():
    log(f"{'='*50}")
    log(f"START  Dataset={DATASET}  Resume={RESUME}")
    log(f"{'='*50}")

    loader = DataLoader(DATASET)
    X, y, cv_df, fold_cols = loader.load_data()

    le       = LabelEncoder()
    y_enc    = le.fit_transform(y)
    is_multi = len(le.classes_) > 2

    log(f"Classes: {list(le.classes_)}  is_multi={is_multi}")

    done_keys    = load_done_keys() if RESUME else set()
    models       = get_classifiers(Config.SEED)
    total_folds  = len(fold_cols)
    total_models = len(models)
    total_tasks  = total_folds * total_models
    done_count   = len(done_keys)

    log(f"Tasks  total={total_tasks}  already_done={done_count}  remaining={total_tasks - done_count}")

    task_idx = 0

    for fi, fold_col in enumerate(fold_cols, 1):
        log("")
        log(f">>> Fold [{fi}/{total_folds}]  {fold_col}  <<<")

        train_idx = cv_df[fold_col] == 0
        test_idx  = cv_df[fold_col] == 1

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y_enc[train_idx], y_enc[test_idx]

        log(f"    Train={X_tr.shape[0]}  Test={X_te.shape[0]}")

        for mi, (model_name, model) in enumerate(models.items(), 1):
            task_idx += 1
            key = (fold_col, model_name)

            # ✅ [추가] SKIP_MODELS에 있는 모델은 건너뜀
            if model_name in SKIP_MODELS:
                log(f"    [{mi}/{total_models}] SKIP   {model_name}  (excluded by SKIP_MODELS)")
                continue

            if key in done_keys:
                log(f"    [{mi}/{total_models}] SKIP   {model_name}  (already done)")
                continue

            log(f"    [{mi}/{total_models}] START  {model_name}  (task {task_idx}/{total_tasks})")
            start = time.time()

            model.fit(X_tr, y_tr)
            log(f"    [{mi}/{total_models}] FIT DONE  {model_name}  elapsed={time.time()-start:.1f}s")

            pred  = model.predict(X_te)
            proba = model.predict_proba(X_te)

            acc           = accuracy_score(y_te, pred)
            f1_macro      = f1_score(y_te, pred, average="macro")
            prec_macro    = precision_score(y_te, pred, average="macro", zero_division=0)
            rec_macro     = recall_score(y_te, pred, average="macro", zero_division=0)
            f1_weighted   = f1_score(y_te, pred, average="weighted")
            prec_weighted = precision_score(y_te, pred, average="weighted", zero_division=0)
            rec_weighted  = recall_score(y_te, pred, average="weighted", zero_division=0)

            try:
                auc = roc_auc_score(
                    y_te,
                    proba if is_multi else proba[:, 1],
                    multi_class="ovr" if is_multi else None
                )
            except Exception:
                auc = 0.5

            elapsed = time.time() - start

            log(f"    [{mi}/{total_models}] DONE   {model_name}  ACC={acc:.4f}  AUC={auc:.4f}  F1_macro={f1_macro:.4f}  time={elapsed:.1f}s")

            row = pd.DataFrame([{
                "Dataset": DATASET, "Round": ROUND_NAME, "Fold": fold_col,
                "Method": METHOD_NAME, "Iter": ITER_NAME, "Model": model_name,
                "ACC": acc, "AUC": auc,
                "F1_Macro": f1_macro, "Prec_Macro": prec_macro, "Rec_Macro": rec_macro,
                "F1_Weighted": f1_weighted, "Prec_Weighted": prec_weighted, "Rec_Weighted": rec_weighted,
                "Time": elapsed
            }])

            header = not METRIC_PATH.exists()
            row.to_csv(METRIC_PATH, mode="a", index=False, header=header)

            del model
            gc.collect()

        log(f">>> Fold [{fi}/{total_folds}] {fold_col} COMPLETE <<<")

    log("")
    log(f"{'='*50}")
    log(f"ALL DONE  Dataset={DATASET}")
    log(f"{'='*50}")


if __name__ == "__main__":
    main()