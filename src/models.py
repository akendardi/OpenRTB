import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import lightgbm
from lightgbm import LGBMClassifier

import optuna

from src.make_data import load_response_dataset, temporal_split
# параметры получены после Optuna-подбора на validation
BEST_PARAMS_LGBM = {'learning_rate': 0.028044280482567942,
                    'num_leaves': 29,
                    'max_depth': 8,
                    'min_child_samples': 250,
                    'subsample': 0.628636142310237,
                    'colsample_bytree': 0.9993204668895291,
                    'lambda_l1': 1.333759253973167e-05,
                    'lambda_l2': 0.0033209010057144686,
                    'objective': 'binary',
                    'random_state': 42,
                    'n_jobs': -1,
                    'verbosity': -1,
                    'n_estimators': 5000,
                    'scale_pos_weight': 11.105909413209277}

def get_train_val_test(df):
    train, val, test = temporal_split(df)

    X_train, y_train = train.drop("target", axis=1), train["target"]
    X_val, y_val = val.drop("target", axis=1), val["target"]
    X_test, y_test = test.drop("target", axis=1), test["target"]

    return X_train, y_train, X_val, y_val, X_test, y_test


def get_features_df(df, is_baseline = False):
    if is_baseline:
        features = ["bidfloor", "hour_of_day", "connection_type", "is_interstitial", "target"]
    else:
        drop_cols = ["exchange_id", "timestamp"]
        features = [col for col in df.columns if col not in drop_cols]

    df = df[features]
    return df



def fit_logistic_regression(need_dsp=None, is_baseline=False):
    df: pd.DataFrame = load_response_dataset(need_dsp)
    if is_baseline:
        df = get_features_df(df, True)
    else:
        df = get_features_df(df)

    X_train, y_train, X_val, y_val, X_test, y_test = get_train_val_test(df)

    num_features = X_train.select_dtypes(exclude="category").columns.tolist()
    cat_features = X_train.select_dtypes(include="category").columns.tolist()

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ])

    model = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(
            random_state=42,
            class_weight="balanced",
            max_iter=1000
        ))
    ])

    model.fit(X_train, y_train)

    return evaluate_model(model, X_val, y_val, X_test, y_test)


def fit_lgbm(need_dsp=None, is_baseline=False, tuned=False, return_model = False):
    df: pd.DataFrame = load_response_dataset(need_dsp)
    if is_baseline:
        df = get_features_df(df, True)
    else:
        df = get_features_df(df)

    X_train, y_train, X_val, y_val, X_test, y_test = get_train_val_test(df)

    cat_features = X_train.select_dtypes(include="category").columns.tolist()
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos

    if tuned and BEST_PARAMS_LGBM:
        model = LGBMClassifier(**BEST_PARAMS_LGBM)
    else:
        model = LGBMClassifier(
            objective="binary",
            scale_pos_weight=scale_pos_weight,
            verbose=-1,
            random_state=42,
            n_jobs=-1
        )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_features,
        eval_metric="average_precision",
        callbacks=[lightgbm.callback.early_stopping(50), lightgbm.callback.log_evaluation(50)]
    )
    if return_model:
        return model
    return evaluate_model(model, X_val, y_val, X_test, y_test)


def evaluate_model(model, X_val, y_val, X_test, y_test):
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, val_proba)

    f1_scores = 2 * precision * recall / (precision + recall + 1e-9)

    best_idx = f1_scores[:-1].argmax()
    best_threshold = thresholds[best_idx]

    test_pred = (test_proba >= best_threshold).astype(int)

    metrics = pd.DataFrame({
        "response_rate": [
            y_val.mean(),
            y_test.mean(),
        ],
        "pr_auc": [
            average_precision_score(y_val, val_proba),
            average_precision_score(y_test, test_proba),
        ],
        "roc_auc": [
            roc_auc_score(y_val, val_proba),
            roc_auc_score(y_test, test_proba),
        ],
        "brier": [
            brier_score_loss(y_val, val_proba),
            brier_score_loss(y_test, test_proba),
        ],
        "f1": [
            f1_scores[:-1].max(),
            f1_score(y_test, test_pred),
        ],
        "threshold": [
            best_threshold,
            best_threshold,
        ],
    }, index=["val", "test"])

    return metrics


def tune_lgbm(need_dsp=None, n_trials=50):
    df: pd.DataFrame = load_response_dataset(need_dsp)
    df = get_features_df(df)

    X_train, y_train, X_val, y_val, X_test, y_test = get_train_val_test(df)

    cat_features = X_train.select_dtypes(include="category").columns.tolist()
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos

    def objective(trial):
        params = {
            "objective": "binary",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
            "n_estimators": 5000,

            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        }
        model = LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="average_precision",
            categorical_feature=cat_features,
            callbacks=[
                lightgbm.early_stopping(
                    50,
                    verbose=False
                )
            ]
        )
        val_proba = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(
            y_val,
            val_proba
        )
        return pr_auc

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(
        objective,
        n_trials=n_trials
    )

    best_params = {
        **study.best_params,
        "objective": "binary",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
        "n_estimators": 5000,
        "scale_pos_weight": scale_pos_weight,
    }

    best_model = LGBMClassifier(
        **best_params
    )

    best_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        categorical_feature=cat_features,
        callbacks=[
            lightgbm.early_stopping(50),
            lightgbm.log_evaluation(50),
        ]
    )

    return best_params, evaluate_model(best_model, X_val, y_val, X_test, y_test)


def calibrate_lgbm(model, need_dsp = None):
    df: pd.DataFrame = load_response_dataset(need_dsp)
    df = get_features_df(df)

    _, _, X_val, y_val, X_test, y_test = get_train_val_test(df)

    calibrated_model = CalibratedClassifierCV(
        estimator=model,
        method="isotonic",
        cv="prefit"
    )

    calibrated_model.fit(X_val, y_val)
    raw_test_proba = model.predict_proba(X_test)[:, 1]
    cal_test_proba = calibrated_model.predict_proba(X_test)[:, 1]

    metrics_df = pd.DataFrame({
        "brier": [
            brier_score_loss(y_test, raw_test_proba),
            brier_score_loss(y_test, cal_test_proba),
        ],
        "pr_auc": [
            average_precision_score(y_test, raw_test_proba),
            average_precision_score(y_test, cal_test_proba),
        ],
        "roc_auc": [
            roc_auc_score(y_test, raw_test_proba),
            roc_auc_score(y_test, cal_test_proba),
        ],
    }, index=["raw", "calibrated"])

    return metrics_df