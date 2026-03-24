#!/bin/bash
# 3-Tier Combined Ranking + TabPFN Stacking
# SHAP(1-500) -> RF Gini(501-6000) -> LR(6001+)

cd /project/ahnailab/jys0207/rna2/03_24_combined_ranking_stacking/

PYTHON="/home/jys0207/.conda/envs/mi_rna/bin/python"
GINI_BASE="/project/ahnailab/jys0207/rna2/03_20_rf_gini_importance/results"

for i in 1 2 3 4 5
do
    SPLIT_NAME="R1_F${i}"
    SPLIT_COL="R1:F${i}"

    OUT="/project/ahnailab/jys0207/rna2/03_24_combined_ranking_stacking/final_results/${SPLIT_NAME}"
    LOG="/project/ahnailab/jys0207/rna2/03_24_combined_ranking_stacking/final_logs/nohup_${SPLIT_NAME}.log"

    GINI_DIR="${GINI_BASE}/${SPLIT_NAME}"

    # LR ranking directory (fold-specific)
    if [ "$i" -eq 1 ]; then
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS"
        # F1: LR + Gini intersection = 8 datasets
        DATASETS="BLCA BRCA COADREAD GEA KIRCKICH SKCM THCA UCEC"
    else
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS_${SPLIT_NAME}"
        # F2-F5: LR + Gini intersection = 8 datasets
        DATASETS="BLCA BRCA HNSC KIRCKICH LUAD LUSC SKCM THCA"
    fi

    mkdir -p "${OUT}" "$(dirname "${LOG}")"

    echo "=================================================================="
    echo "Starting [${SPLIT_NAME}] - split_col=${SPLIT_COL}"
    echo "  RANK_DIR=${RANK_DIR}"
    echo "  GINI_DIR=${GINI_DIR}"
    echo "  DATASETS=${DATASETS}"
    echo "=================================================================="

    env PYTHONUNBUFFERED=1 \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
      $PYTHON -u combined_ranking_stacking.py \
        --datasets ${DATASETS} \
        --split_col "${SPLIT_COL}" \
        --rank_dir "${RANK_DIR}" \
        --gini_dir "${GINI_DIR}" \
        --out_dir "${OUT}" \
        --device "cuda:0" \
        --gpu_index 0 \
        --n_estimators 32 \
        --shap_n_estimators 8 \
        --shap_top_n 500 \
        --cpu_threads 2 \
        --torch_threads 1 \
        --shap_threads 2 \
        --n_folds 5 \
        --seed 42 \
        --paper_k_time 15 \
      > "${LOG}" 2>&1

    echo "[${SPLIT_NAME}] Completed! Log saved to: ${LOG}"
    echo "------------------------------------------------------------------"
done

echo "All 5 splits done."
