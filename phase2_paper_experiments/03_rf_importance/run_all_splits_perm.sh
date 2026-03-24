#!/bin/bash
cd /project/ahnailab/jys0207/rna2/03_19_rf_perm_importance/

PYTHON="/home/jys0207/.conda/envs/mi_rna/bin/python"
DATASETS="BRCA BLCA HNSC LUAD LUSC SKCM THCA KIRCKICH"

for i in 1 2 3 4 5
do
    SPLIT_COL="R1:F${i}"
    SPLIT_NAME="R1_F${i}"
    OUT_DIR="/project/ahnailab/jys0207/rna2/03_19_rf_perm_importance/results/${SPLIT_NAME}"

    echo "=================================================================="
    echo "Starting [${SPLIT_NAME}] - split_col=${SPLIT_COL}"
    echo "=================================================================="

    $PYTHON -u run_rf_perm_importance.py \
        --datasets ${DATASETS} \
        --split_col "${SPLIT_COL}" \
        --out_dir "${OUT_DIR}" \
        --n_estimators 2000 \
        --n_repeats 50 \
        --record_period 5 \
        --topn_features 6000 \
        --n_jobs 4 \
        --seed 42

    echo "[${SPLIT_NAME}] Completed!"
    echo "------------------------------------------------------------------"
done

echo "All 5 splits x 8 datasets done."
