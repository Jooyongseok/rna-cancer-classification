# RNA-based Cancer Subtype Classification

> Multi-tier feature ranking and TabPFN ensemble stacking for cancer subtype classification using gene expression data (RNA-seq).

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![TabPFN](https://img.shields.io/badge/TabPFN-V2-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)

---

## Overview

This project develops a **3-tier combined feature ranking** strategy for cancer subtype classification across **12 TCGA cancer types** using gene expression data (~20,000 genes). The pipeline combines multiple feature importance methods (SHAP, Random Forest Gini, Logistic Regression) into a unified ranking, then trains **TabPFN ensemble stacking** models for prediction.

### Key Contributions
- **3-Tier Feature Ranking**: SHAP (top 500) + RF Gini (501-6000) + LR (6001+)
- **Anchor-based Block Stacking**: Fixed top-100 anchor features + sliding 400-feature tail blocks
- **5-Fold Cross-Validation**: Robust evaluation across 5 independent train/test splits

---

## Pipeline

```mermaid
graph TD
    A["Gene Expression Data<br/>(~20,000 genes x 12 cancer types)"] --> B["Phase 1: Feature Selection"]

    B --> B1["LR Permutation<br/>Importance"]
    B --> B2["XGBoost<br/>Importance"]
    B --> B3["Mutual Information"]
    B --> B4["PLS-DA"]

    B1 & B2 & B3 & B4 --> C["Initial LR Ranking<br/>(~20,000 features)"]

    C --> D["Phase 2: 3-Tier Combined Ranking"]

    D --> D1["Tier 1: TabPFN SHAP<br/>(Rank 1-500)"]
    D --> D2["Tier 2: RF Gini<br/>(Rank 501-6000)"]
    D --> D3["Tier 3: LR Baseline<br/>(Rank 6001+)"]

    D1 & D2 & D3 --> E["Unified Feature Ranking"]

    E --> F["Block Construction<br/>Anchor(100) + Tail(400) = 500 per block"]

    F --> G["TabPFN V2 Base Models<br/>(5-fold OOF + Test Proba)"]

    G --> H["LogisticRegression<br/>Meta-Learner Stacking"]

    H --> I["Cancer Subtype<br/>Prediction"]

    style D1 fill:#e1f5fe
    style D2 fill:#fff3e0
    style D3 fill:#f3e5f5
    style I fill:#c8e6c9
```

---

## Cancer Types

| Dataset | Cancer Type | Samples | Classes |
|---------|------------|---------|---------|
| BLCA | Bladder Urothelial Carcinoma | 399 | 6 |
| BRCA | Breast Invasive Carcinoma | ~1,000 | 4 |
| COADREAD | Colorectal Adenocarcinoma | ~450 | 6 |
| GEA | Gastroesophageal Adenocarcinoma | ~460 | 7 |
| HNSC | Head and Neck Squamous Cell Carcinoma | 506 | 5 |
| KIRCKICH | Kidney Renal Cell Carcinoma | ~900 | 5 |
| LGGGBM | Low-Grade Glioma / Glioblastoma | 782 | 7 |
| LUAD | Lung Adenocarcinoma | 500 | 5 |
| LUSC | Lung Squamous Cell Carcinoma | 460 | 6 |
| SKCM | Skin Cutaneous Melanoma | ~470 | 4 |
| THCA | Thyroid Carcinoma | ~500 | 5 |
| UCEC | Uterine Corpus Endometrial Carcinoma | ~500 | 4 |

---

## Methods

### Feature Selection (Phase 1)
| Method | Description | Parameters |
|--------|-------------|------------|
| **LR Permutation** | L1-regularized Logistic Regression + 50-repeat permutation importance | C=0.5, solver=liblinear |
| **XGBoost** | Gradient boosting feature importance (dual-GPU) | n_estimators=2000, lr=0.01 |
| **Mutual Information** | MI score between features and target | n_neighbors=3 |
| **PLS-DA** | Partial Least Squares weight vector magnitude | n_components=20 |

### Feature Ranking (Phase 2)
| Tier | Source | Rank Range | Method |
|------|--------|------------|--------|
| **Tier 1** | TabPFN SHAP | 1 - 500 | SHAP permutation on TabPFN (n_est=8) |
| **Tier 2** | RF Gini | 501 - 6,000 | RandomForest MDI (n_est=2000) |
| **Tier 3** | LR Baseline | 6,001+ | OOF neg-log-loss permutation |

### Ensemble Stacking
| Component | Configuration |
|-----------|--------------|
| Base Model | TabPFN V2 (n_estimators=32, OOM fallback) |
| Block Size | 500 features (100 anchor + 400 tail) |
| Internal CV | 5-fold StratifiedKFold |
| Meta-Learner | LogisticRegression (max_iter=2000, lbfgs) |
| Evaluation | Accuracy, F1-weighted, AUROC-weighted, Log Loss |

---

## Project Structure

```
rna-cancer-classification/
├── README.md
├── requirements.txt
├── .gitignore
│
├── phase1_feature_selection/          # Feature selection & initial training
│   ├── config.py                      # Path & experiment configuration
│   ├── data_loader.py                 # TSV data loader with CV fold alignment
│   ├── methods/
│   │   ├── xgboost_selection.py       # XGBoost feature importance
│   │   ├── lr_permutation.py          # LR + permutation importance (50 repeats)
│   │   ├── mutual_info.py            # Mutual information scoring
│   │   └── pls_da.py                 # PLS-DA weight-based ranking
│   ├── training/
│   │   ├── tabpfn_base.py            # TabPFN single-slice training (M1-M5)
│   │   └── tabpfn_all_slices.py      # TabPFN all-slice training (M1-M42)
│   └── stacking/
│       └── lr_stacking.py            # LogReg stacking on OOF probabilities
│
├── phase2_paper_experiments/          # Paper-level experiments
│   ├── config.py                      # Experiment configuration
│   ├── data_loader.py                 # Data loader (DataLoader class)
│   ├── model_utils.py                 # 9 ML model wrappers
│   ├── 01_ml_baseline/               # 9-model comparison (LR, XGB, RF, LGBM, etc.)
│   ├── 02_lr_stacking/               # LR-ranked TabPFN stacking + SHAP analysis
│   ├── 03_rf_importance/             # RF Gini + permutation importance (50 repeats)
│   └── 04_combined_ranking/          # 3-Tier combined ranking + final stacking
│
├── notebooks/                         # Analysis & visualization
│   ├── analysis.ipynb
│   └── tabpfn_experiments.ipynb
│
└── docs/                              # Documentation
```

---

## Quick Start

### Prerequisites
```bash
conda create -n mi_rna python=3.10
conda activate mi_rna
pip install -r requirements.txt
```

### Data Setup
Place TCGA gene expression data in the configured data directory:
```
{DATA_DIR}/{DATASET}_v12_20210228.tsv          # Gene expression matrix
{DATA_DIR}/{DATASET}_CVfolds_5FOLD_v12_20210228.tsv  # CV fold assignments
```

### Run Phase 1: Feature Selection
```bash
cd phase1_feature_selection/methods/
python lr_permutation.py      # LR permutation importance
python xgboost_selection.py   # XGBoost importance
python mutual_info.py         # Mutual information
python pls_da.py              # PLS-DA
```

### Run Phase 2: Combined Ranking Stacking
```bash
cd phase2_paper_experiments/04_combined_ranking/
bash run_all_splits.sh        # Runs all 5 folds x 8 datasets
```

### Monitor Progress
```bash
tail -f final_logs/nohup_R1_F1.log
```

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10 |
| **Deep Learning** | PyTorch, TabPFN V2 |
| **ML Framework** | scikit-learn, XGBoost, LightGBM, CatBoost |
| **Explainability** | SHAP (tabpfn_extensions) |
| **Data** | pandas, numpy |
| **Compute** | CUDA GPU (with CPU fallback) |

---

## License

This project is part of academic research at Ajou University AI & Bioinformatics Lab.
