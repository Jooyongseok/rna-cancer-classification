#!/bin/bash

# 작업 디렉토리 이동 (파이썬 파일이 있는 곳)
cd /project/ahnailab/jys0207/rna2/03_05/

for i in 1 2 3 4 5
do
    SPLIT_NAME="R1_F${i}"       # 예: R1_F1
    SPLIT_COL="R1:F${i}"        # 예: R1:F1

    echo "=================================================================="
    echo "Starting [${SPLIT_NAME}] Pipeline..."
    echo "=================================================================="

    # ⭐️ 출력 결과 및 로그 저장 경로 (jys0207 경로로 변경)
    OUT="/project/ahnailab/jys0207/rna2/03_05/final_results/${SPLIT_NAME}/lr_only_stacking"
    LOG="/project/ahnailab/jys0207/rna2/03_05/final_logs/nohup_${SPLIT_NAME}_lr_only_stacking.log"
    
    # ⭐️ 데이터(LR 피처 순위) 가져오는 경로 (jud9679 경로 유지)
    if [ "$i" -eq 1 ]; then
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS"
    else
        RANK_DIR="/project/ahnailab/jud9679/paper2/artifacts/features/LR_OOF_NEGLOGLOSS_${SPLIT_NAME}"
    fi

    # 출력 및 로그 폴더 생성
    mkdir -p "${OUT}" "$(dirname "${LOG}")"

    # 파이썬 실행
    env PYTHONUNBUFFERED=1 \
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
      python -u paper2_ranked_stacking_lr_only.py \
        --datasets BRCA KIRCKICH SKCM THCA BLCA HNSC LUAD LUSC \
        --split_col "${SPLIT_COL}" \
        --rank_dir "${RANK_DIR}" \
        --out_dir "${OUT}" \
        --device "cuda:0" \
        --gpu_index 0 \
        --n_estimators 32 \
        --cpu_threads 2 \
        --torch_threads 1 \
        --n_folds 5 \
        --seed 42 \
        --paper_k_time 15 \
      > "${LOG}" 2>&1
      
    echo "[${SPLIT_NAME}] Completed! Log saved to: ${LOG}"
    echo "------------------------------------------------------------------"
done

echo "🎉 All 5 splits (R1_F1 ~ R1_F5) have been successfully processed."