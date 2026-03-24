from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


def get_classifiers(seed):
    models = {}

    models["LogisticReg"] = LogisticRegression(
        max_iter=3000,
        solver="lbfgs",
        n_jobs=32,
        random_state=seed
    )

    models["XGBoost"] = XGBClassifier(
        n_estimators=3000,
        learning_rate=0.01,
        eval_metric="logloss",
        n_jobs=32,
        random_state=seed
    )

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=3000,
        n_jobs=32,
        random_state=seed
    )

    if CatBoostClassifier:
        models["CatBoost"] = CatBoostClassifier(
            n_estimators=3000,
            learning_rate=0.01,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            task_type="CPU"
        )

    if LGBMClassifier:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=3000,
            learning_rate=0.01,
            n_jobs=32,
            random_state=seed,
            verbose=-1
        )

    models["AdaBoost"] = AdaBoostClassifier(
        n_estimators=3000,
        random_state=seed
    )

    models["ExtraTrees"] = ExtraTreesClassifier(
        n_estimators=3000,
        n_jobs=32,
        random_state=seed
    )

    models["GradientBoosting"] = GradientBoostingClassifier(
        n_estimators=1000,
        learning_rate=0.01,
        max_depth=5,
        subsample=0.8,
        random_state=seed
    )

    models["SVM_RBF"] = SVC(
        kernel="rbf",
        probability=True,
        cache_size=2000,
        random_state=seed
    )

    return models