import os
from pathlib import Path
import numpy as np
import pandas as pd

# MLflow: permite usar el file store local (mlruns/)
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import mlflow
import mlflow.sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
MLFLOW_DIR = ROOT / "mlruns"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta los valores extremos usando Q3 + 1.5 * IQR (solo en train)."""
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        if self.columns is None:
            self.columns_ = X.select_dtypes(include="number").columns
        else:
            self.columns_ = self.columns
            
        self.bounds_ = {}
        for col in self.columns_:
            q1 = X[col].quantile(0.25)
            q3 = X[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds_[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return self

    def transform(self, X):
        X_out = X.copy()
        for col in self.columns_:
            lower, upper = self.bounds_[col]
            # Nos aseguramos de que el límite inferior no sea negativo (ej. ingresos o líneas de crédito)
            X_out[col] = X_out[col].clip(lower=max(lower, 0), upper=upper)
        return X_out


def evaluate_cv(model, X: pd.DataFrame, y: pd.Series, cv=CV) -> tuple[dict, np.ndarray]:
    """CV manual sobre folds estratificados. Devuelve métricas y OOF."""
    aucs, pr_aucs, kss, briers = [], [], [], []
    oof_probs = np.zeros(len(y), dtype=float)

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = probs

        aucs.append(roc_auc_score(y_val, probs))
        pr_aucs.append(average_precision_score(y_val, probs))
        kss.append(ks_2samp(probs[y_val == 1], probs[y_val == 0]).statistic)
        briers.append(brier_score_loss(y_val, probs))

    metrics = {
        "auc_mean":    float(np.mean(aucs)),    "auc_std":    float(np.std(aucs)),
        "pr_auc_mean": float(np.mean(pr_aucs)), "pr_auc_std": float(np.std(pr_aucs)),
        "ks_mean":     float(np.mean(kss)),     "ks_std":     float(np.std(kss)),
        "brier_mean":  float(np.mean(briers)),  "brier_std":  float(np.std(briers)),
        "gini_mean":   2 * float(np.mean(aucs)) - 1,
    }
    return metrics, oof_probs


def setup_mlflow(experiment_name="credit_scoring_models"):
    """Configura el tracking URI al file store local (mlruns/)."""
    mlflow.set_tracking_uri(MLFLOW_DIR.resolve().as_uri())
    mlflow.set_experiment(experiment_name)


def log_run(run_name: str, model, X: pd.DataFrame, y: pd.Series,
            feature_groups: list[str], extra_params: dict = None) -> tuple[dict, np.ndarray]:
    """Loguea un run de benchmark de features en MLflow y devuelve (métricas, OOF)."""
    mlflow.set_tracking_uri(MLFLOW_DIR.resolve().as_uri())
    mlflow.set_experiment("credit_scoring_features")

    # Calculamos una sola vez: métricas y oof_probs
    metrics, oof = evaluate_cv(model, X, y) 
    
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model":      type(model).__name__,
            "groups":     ",".join(feature_groups) or "baseline",
            "n_features": X.shape[1],
            "cv_folds":   CV.get_n_splits(),
            **(extra_params or {}),
        })
        mlflow.log_metrics(metrics)
        
    return metrics, oof


def baseline_logit() -> Pipeline:
    return Pipeline([
        # Al agregar .set_output, el imputer devuelve un DataFrame de Pandas
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("winsorizer", Winsorizer(columns=["monthly_income", "open_credit_lines", "real_estate_loans"])),
        ("scaler",  StandardScaler()),
        ("clf",     LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)),
    ])

def baseline_rf() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("winsorizer", Winsorizer(columns=["monthly_income", "open_credit_lines", "real_estate_loans"])),
        ("clf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, max_depth=None,
            n_jobs=-1, random_state=42,
        )),
    ])

def baseline_lgbm() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("winsorizer", Winsorizer(columns=["monthly_income", "open_credit_lines", "real_estate_loans"])),
        ("clf", LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            n_jobs=-1, random_state=42, verbose=-1,
        )),
    ])

def lgbm_tuned() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas")),
        ("winsorizer", Winsorizer(columns=["monthly_income", "open_credit_lines", "real_estate_loans"])),
        ("clf", LGBMClassifier(
            n_estimators=500, 
            learning_rate=0.01, 
            num_leaves=31,
            min_child_samples=20, 
            subsample=0.85, 
            subsample_freq=1,
            colsample_bytree=0.7, 
            reg_alpha=0.0, 
            reg_lambda=1.0,
            n_jobs=-1, 
            random_state=42, 
            verbose=-1,
        )),
    ])

def log_final_model(pipeline, metrics: dict, metadata_path: Path, policy_curve_path: Path, 
                    extra_params: dict = None, business_metrics: dict = None):
    """Loguea el modelo final, métricas y artefactos en MLflow."""
    setup_mlflow()
    with mlflow.start_run(run_name="final-lgbm-production"):
        mlflow.log_params({
            "model_family": "LightGBM tuned",
            "n_features": pipeline.named_steps["clf"].n_features_in_,
            "cv_folds": 5,
            **(extra_params or {})
        })
        
        mlflow.log_metrics({
            **metrics,
            **(business_metrics or {})
        })
        
        if metadata_path.exists():
            mlflow.log_artifact(str(metadata_path))
        if policy_curve_path.exists():
            mlflow.log_artifact(str(policy_curve_path))
        
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            registered_model_name="CreditScoringLGBM",
            serialization_format="skops",
            skops_trusted_types=[
                "collections.OrderedDict",
                "lightgbm.basic.Booster",
                "lightgbm.sklearn.LGBMClassifier",
                "numpy.dtype",
		"src.train.Winsorizer",
            ],
        )
        print(f"✅ MLflow run ID: {mlflow.active_run().info.run_id}")