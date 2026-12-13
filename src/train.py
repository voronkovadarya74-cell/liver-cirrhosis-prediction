import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.metrics import log_loss, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import SELECTED_FEAT_PARAMS, create_medical_features, make_catboost_preprocessor

CLASSES = ["C", "D"]
RANDOM_STATE = 42
MODELS_DIR = Path("models")
LOCAL_TRAIN_PATH = Path("data/raw/train.csv")
DATA_URL = "https://raw.githubusercontent.com/voronkovadarya74-cell/liver-cirrhosis-prediction/main/data/raw/train.csv"

def get_data() -> tuple[pd.DataFrame, pd.Series]:
   data_source = LOCAL_TRAIN_PATH if LOCAL_TRAIN_PATH.exists() else DATA_URL
   train = pd.read_csv(data_source).drop(columns=["id"])
   train_clear = train[train["Status"] != "CL"].copy()
   X = train_clear.drop(columns=["Status"])
   y = (train_clear["Status"] == "D").astype(int)

   return (X,y)


def run_training(n_trials: int = 50) -> None:
    """Полный цикл переобучения: подбор параметров через Optuna, калибровка порога F2 и экспорт."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = get_data()

    sample_catboost_df = create_medical_features(X.iloc[:5], **SELECTED_FEAT_PARAMS)
    cat_cols = sample_catboost_df.select_dtypes(include=["category", "object"]).columns.tolist()

    pipe_catboost = Pipeline([
        ("feat_gen", FunctionTransformer(create_medical_features, kw_args=SELECTED_FEAT_PARAMS)),
        ("preprocessor", make_catboost_preprocessor(df=sample_catboost_df)),
        ("clf", CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="Logloss",
                cat_features=tuple(cat_cols),
                random_seed=RANDOM_STATE,
                thread_count=1, 
                verbose=False,
                allow_writing_files=False,
        ))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_splits = list(cv.split(X, y))

    def build_catboost_optuna(trial: optuna.Trial | optuna.trial.FrozenTrial) -> Pipeline:
        params = {
            "clf__iterations": trial.suggest_int("iterations", 200, 700, step=100),
            "clf__depth": trial.suggest_int("depth", 3, 6),
            "clf__learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
            "clf__l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "clf__random_strength": trial.suggest_float("random_strength", 0.5, 5.0, log=True),
            "clf__subsample": trial.suggest_float("subsample", 0.65, 1.0),
        }
        return clone(pipe_catboost).set_params(**params)

    def objective_catboost(trial: optuna.Trial) -> float:
        model = build_catboost_optuna(trial)
        scores = cross_val_score(
            model, X, y, cv=cv_splits, scoring="neg_log_loss", n_jobs=-1
        )
        return float(scores.mean())

    print(f"Запуск поиска гиперпараметров Optuna ({n_trials} испытаний)...")
    study_cb = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=12),
    )
    study_cb.optimize(objective_catboost, n_trials=n_trials)

    best_catboost = build_catboost_optuna(study_cb.best_trial)
    print(f"Лучший CV Log Loss (Optuna): {-study_cb.best_value:.5f}")
    print("Найденные параметры:", study_cb.best_params)

    oof_proba_cb = cross_val_predict(
        cast(Any, best_catboost), X, y, cv=cv_splits, method="predict_proba", n_jobs=-1
    )[:, 1]

    prec_cat, rec_cat, thr_cat = precision_recall_curve(y, oof_proba_cb)
    prec_cat, rec_cat = prec_cat[:-1], rec_cat[:-1]
    f2_scores_cat = (5 * prec_cat * rec_cat) / np.maximum(4 * prec_cat + rec_cat, 1e-12)
    best_thr_cat = float(thr_cat[int(np.argmax(f2_scores_cat))])

    best_catboost_fitted = clone(best_catboost).set_params(clf__thread_count=-1).fit(X, y)
    cb_model = best_catboost_fitted.named_steps["clf"]

    model_path = MODELS_DIR / "cirrhosis_catboost_model.cbm"
    meta_path = MODELS_DIR / "cirrhosis_catboost_meta.json"

    cb_model.save_model(str(model_path))

    metadata = {
        "threshold": best_thr_cat,
        "feature_params": SELECTED_FEAT_PARAMS,
        "classes": CLASSES,
        "cat_cols": cat_cols,
        "feature_order": list(cb_model.feature_names_ or []),
        "best_params": study_cb.best_params,
        "oof_log_loss": round(float(log_loss(y, oof_proba_cb)), 4),
    }
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Обучение завершено. Модель сохранена в '{model_path}', порог F2: {best_thr_cat:.3f}")


if __name__ == "__main__":
    run_training()
