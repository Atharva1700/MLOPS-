

import os
import warnings
import logging

import numpy as np
import pandas as pd
import joblib

import mlflow
import mlflow.sklearn
import mlflow.pytorch

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    f1_score, precision_score, recall_score
)
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# ── All config in one place ──────────────────────────────────────────
EXPERIMENT_NAME  = "churn-prediction-experiment"
MODEL_NAME       = "uber-churn-xgboost"
# Define project root two levels up from this script's directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Construct full absolute path to the parquet file
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "churn_features.parquet")
MODEL_OUTPUT_DIR = "models"
RANDOM_STATE     = 42
TEST_SIZE        = 0.2
N_CV_FOLDS       = 5

XGB_PARAMS = {
    "n_estimators":     300,
    "learning_rate":    0.05,
    "max_depth":        5,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "random_state":     42,
    "eval_metric":      "logloss",
}

PYTORCH_PARAMS = {
    "hidden_dim_1": 64,
    "hidden_dim_2": 32,
    "dropout":      0.3,
    "lr":           0.001,
    "epochs":       50,
    "batch_size":   64,
}

def load_features(path: str):
    """Load processed parquet and split into X and y."""
    df = pd.read_parquet(path)
    logger.info(f"Loaded features: {df.shape[0]:,} rows x {df.shape[1]} cols")

    X = df.drop(columns=["Churn"]).astype(np.float32)
    y = df["Churn"].astype(np.int32)

    logger.info(f"Class 0 (stay):  {(y==0).sum():,}")
    logger.info(f"Class 1 (churn): {(y==1).sum():,}")
    logger.info(f"Churn rate:      {y.mean():.1%}")
    return X, y


def prepare_data(X, y):
    """
    Train/test split + StandardScaler for PyTorch.

    WHY stratify=y:
      Keeps churn ratio (~26.5%) identical in both train and test splits.
      Without this, one split might have 40% churn -- different problem.

    WHY fit scaler only on train:
      If we fit on the full dataset, test data leaks into the scaler.
      The model would have seen test distribution during training.
      Always: fit on train, transform both train and test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Scale ONLY for PyTorch -- XGBoost does not need this
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)   # fit + transform on train
    X_test_sc  = scaler.transform(X_test)         # transform only on test

    logger.info(f"Train: {len(X_train):,}  Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, scaler

class ChurnMLP(nn.Module):
    """
    3-layer MLP for binary churn classification.

    Architecture chosen for tabular data with ~26 features:
    - Wide first layer (64): learns all feature combinations
    - Narrower second layer (32): distils to higher-order patterns
    - Single output + Sigmoid: probability of churn

    Dropout prevents overfitting.
    BatchNorm stabilises training.
    """
    def __init__(self, input_dim: int, params: dict):
        super(ChurnMLP, self).__init__()

        h1 = params["hidden_dim_1"]   # 64
        h2 = params["hidden_dim_2"]   # 32
        dr = params["dropout"]        # 0.3

        self.network = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dr),

            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dr),

            nn.Linear(h2, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)

def train_xgboost(X_train, X_test, y_train, y_test):
    """
    Train XGBoost with 5-fold stratified CV + full MLflow tracking.
    Returns: (trained_model, metrics_dict, mlflow_run_id)
    """
    logger.info("\n--- Training XGBoost ---")
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    with mlflow.start_run(run_name="xgboost_churn") as run:

        # Log all hyperparameters -- the reproducibility contract
        mlflow.log_params(XGB_PARAMS)
        mlflow.log_param("n_cv_folds", N_CV_FOLDS)
        mlflow.log_param("test_size",  TEST_SIZE)

        # ── Step 1: Cross-validation ──────────────────────────────────
        skf = StratifiedKFold(
            n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
        )
        cv_aucs = []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr  = X_train.iloc[tr_idx]
            X_val = X_train.iloc[val_idx]
            y_tr  = y_train.iloc[tr_idx]
            y_val = y_train.iloc[val_idx]

            # Handle class imbalance in this fold
            pos_ratio = (y_tr == 0).sum() / (y_tr == 1).sum()

            fold_model = XGBClassifier(
                **XGB_PARAMS,
                scale_pos_weight=pos_ratio
            )
            fold_model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False
            )

            fold_auc = roc_auc_score(
                y_val, fold_model.predict_proba(X_val)[:, 1]
            )
            cv_aucs.append(fold_auc)
            mlflow.log_metric(f"cv_fold_{fold}_auc", round(fold_auc, 4))
            logger.info(f"  Fold {fold+1}/{N_CV_FOLDS}: AUC = {fold_auc:.4f}")

        cv_mean = float(np.mean(cv_aucs))
        cv_std  = float(np.std(cv_aucs))
        mlflow.log_metric("cv_auc_mean", round(cv_mean, 4))
        mlflow.log_metric("cv_auc_std",  round(cv_std,  4))
        logger.info(f"CV AUC: {cv_mean:.4f} +/- {cv_std:.4f}")

        # ── Step 2: Final model on full training set ──────────────────
        pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()
        final_model = XGBClassifier(**XGB_PARAMS, scale_pos_weight=pos_ratio)
        final_model.fit(X_train, y_train, verbose=False)

        # ── Evaluate on held-out test set ─────────────────────────────
        y_proba = final_model.predict_proba(X_test)[:, 1]
        y_pred  = (y_proba >= 0.5).astype(int)

        metrics = {
            "test_accuracy":  round(float(accuracy_score(y_test,  y_pred)),        4),
            "test_auc_roc":   round(float(roc_auc_score(y_test,   y_proba)),        4),
            "test_f1":        round(float(f1_score(y_test,        y_pred)),         4),
            "test_precision": round(float(precision_score(y_test, y_pred)),         4),
            "test_recall":    round(float(recall_score(y_test,    y_pred)),         4),
        }
        mlflow.log_metrics(metrics)

        # ── Save model to MLflow registry + local disk ────────────────
        mlflow.sklearn.log_model(
            final_model,
            artifact_path="xgboost_model",
            registered_model_name=MODEL_NAME
        )
        model_path = os.path.join(MODEL_OUTPUT_DIR, "xgboost_churn.pkl")
        joblib.dump(final_model, model_path)
        mlflow.log_artifact(model_path)

        logger.info(f"XGBoost results: {metrics}")
        logger.info(f"MLflow run ID:   {run.info.run_id}")
        return final_model, metrics, run.info.run_id
    

def train_pytorch(X_train_sc, X_test_sc, y_train, y_test):
    """
    Train PyTorch MLP for comparison with XGBoost.
    Both logged in MLflow -- results directly comparable.
    """
    logger.info("\n--- Training PyTorch MLP ---")

    # Convert numpy/pandas to PyTorch tensors
    X_tr_t = torch.FloatTensor(X_train_sc)
    y_tr_t = torch.FloatTensor(y_train.values)
    X_te_t = torch.FloatTensor(X_test_sc)

    # DataLoader batches and shuffles training data each epoch
    dataset    = TensorDataset(X_tr_t, y_tr_t)
    dataloader = DataLoader(
        dataset,
        batch_size=PYTORCH_PARAMS["batch_size"],
        shuffle=True
    )

    input_dim = X_tr_t.shape[1]
    model     = ChurnMLP(input_dim, PYTORCH_PARAMS)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=PYTORCH_PARAMS["lr"]
    )

    with mlflow.start_run(run_name="pytorch_mlp_churn"):
        mlflow.log_params(PYTORCH_PARAMS)
        mlflow.log_param("model_type", "MLP_3layer")
        mlflow.log_param("input_dim",  input_dim)

        # ── Training loop -- 5 steps every iteration ─────────────────
        for epoch in range(PYTORCH_PARAMS["epochs"]):
            model.train()       # activate Dropout
            epoch_loss = 0.0

            for X_batch, y_batch in dataloader:
                optimizer.zero_grad()               # 1. clear old gradients
                output = model(X_batch)             # 2. forward pass
                loss   = criterion(output, y_batch) # 3. compute loss
                loss.backward()                     # 4. backpropagate
                optimizer.step()                    # 5. update weights
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            mlflow.log_metric("train_loss", round(avg_loss, 4), step=epoch)

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"  Epoch {epoch+1:3d}/{PYTORCH_PARAMS['epochs']}"
                    f"  loss = {avg_loss:.4f}"
                )

        # ── Evaluate ──────────────────────────────────────────────────
        model.eval()            # deactivate Dropout
        with torch.no_grad():   # no gradients needed for prediction
            y_proba = model(X_te_t).numpy()
            y_pred  = (y_proba >= 0.5).astype(int)

        metrics = {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)),  4),
            "test_auc_roc":  round(float(roc_auc_score(y_test,  y_proba)), 4),
            "test_f1":       round(float(f1_score(y_test,       y_pred)),  4),
        }
        mlflow.log_metrics(metrics)
        mlflow.pytorch.log_model(model, "pytorch_model")

        logger.info(f"PyTorch results: {metrics}")
        return model, metrics
    

def main():
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Load and prepare data
    X, y = load_features(PROCESSED_PATH)
    X_train, X_test, y_train, y_test, X_tr_sc, X_te_sc, scaler = prepare_data(X, y)

    # Train both models
    xgb_model, xgb_metrics, run_id = train_xgboost(
        X_train, X_test, y_train, y_test
    )
    pt_model, pt_metrics = train_pytorch(
        X_tr_sc, X_te_sc, y_train, y_test
    )

    # Print comparison report
    print("\n" + "="*52)
    print("  MODEL COMPARISON")
    print("="*52)
    print(f"\n  Metric          XGBoost    PyTorch MLP")
    print(  "  --------------- ---------- -----------")
    for m in ["test_accuracy", "test_auc_roc", "test_f1"]:
        label = m.replace("test_", "").replace("_", " ").title()
        xv = xgb_metrics.get(m, 0)
        pv = pt_metrics.get(m,  0)
        print(f"  {label:<15} {xv:>10.4f} {pv:>11.4f}")

    winner = (
        "XGBoost" if xgb_metrics["test_auc_roc"] > pt_metrics["test_auc_roc"]
        else "PyTorch MLP"
    )
    print(f"\n  Winner (AUC-ROC): {winner}")
    print(f"  MLflow run ID:    {run_id}")
    print(f"\n  View UI: mlflow ui")
    print(f"  Then open: http://127.0.0.1:5000")
    print("="*52 + "\n")


if __name__ == "__main__":
    main()