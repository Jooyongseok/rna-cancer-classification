#!/bin/bash
cd /project/ahnailab/jys0207/rna2/03_20_rf_gini_importance/

PYTHON="/home/jys0207/.conda/envs/mi_rna/bin/python"
DATASETS="BLCA BRCA COADREAD GEA HNSC KIRCKICH LGGGBM LUAD LUSC SKCM THCA UCEC"

for i in 1 2 3 4 5
do
    SPLIT_COL="R1:F${i}"
    SPLIT_NAME="R1_F${i}"
    OUT_DIR="/project/ahnailab/jys0207/rna2/03_20_rf_gini_importance/results/${SPLIT_NAME}"

    # 데이터(LR 피처 순위) 가져오는 경로 - 03_05와 동일하게 스플릿별로 구분
    if [ "$i" -eq 1 ]; then
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS"
    else
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS_${SPLIT_NAME}"
    fi
    CURRENT_DATASETS="${DATASETS}"

    echo "=================================================================="
    echo "Starting [${SPLIT_NAME}] - split_col=${SPLIT_COL}"
    echo "=================================================================="

    env PYTHONUNBUFFERED=1 \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
      $PYTHON -u run_rf_gini_importance.py \
        --datasets ${CURRENT_DATASETS} \
        --split_col "${SPLIT_COL}" \
        --rank_dir "${RANK_DIR}" \
        --out_dir "${OUT_DIR}" \
        --n_estimators 2000 \
        --topn_features 6000 \
        --n_jobs 4 \
        --cpu_threads 4 \
        --seed 42

    echo "[${SPLIT_NAME}] Completed!"
    echo "------------------------------------------------------------------"
done

echo "All 5 splits x 8 datasets done."
