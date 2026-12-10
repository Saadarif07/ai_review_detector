"""
train.py
--------
End-to-end training pipeline for ReviewGuard AI:
  1. Loads a labeled CSV dataset if provided, or auto-generates a realistic
     built-in sample dataset (zero-friction execution).
  2. Performs stratified Train (70%) / Validation (15%) / Test (15%) splitting.
  3. Fits TF-IDF + StandardScaler strictly on the Training split (no data leakage).
  4. Trains a Logistic Regression baseline on the exact same split.
  5. Trains the Regularized ANN (BatchNorm + Dropout + Weight Decay + EarlyStopping).
  6. Trains an Unregularized ANN ablation (no BatchNorm, no Dropout, no EarlyStopping)
     to provide empirical proof of overfitting control.
  7. Saves model weights, preprocessing pipeline, and evaluation metrics to artifacts/.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from features import (
    BEHAVIORAL_FEATURE_NAMES,
    FeaturePipeline,
    generate_sample_dataset,
    standardize_review_dataframe,
)
from model import ReviewGuardANN

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DEFAULT_DATASET_PATH = DATA_DIR / "sample_reviews.csv"
MODEL_PATH = ARTIFACTS_DIR / "reviewguard_ann.pt"
PIPELINE_PATH = ARTIFACTS_DIR / "preprocessing.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_or_create_dataset(csv_path: Optional[Path | str] = None, seed: int = 42) -> Tuple[pd.DataFrame, str]:
    """Load user CSV if provided, otherwise load/auto-generate built-in sample dataset."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if csv_path is not None and Path(csv_path).exists():
        raw_df = pd.read_csv(csv_path)
        df = standardize_review_dataframe(raw_df, require_label=True)
        return df, f"Custom CSV ({Path(csv_path).name})"

    if DEFAULT_DATASET_PATH.exists():
        raw_df = pd.read_csv(DEFAULT_DATASET_PATH)
        df = standardize_review_dataframe(raw_df, require_label=True)
        return df, f"Built-in Sample Dataset ({DEFAULT_DATASET_PATH.name})"

    df = generate_sample_dataset(n_samples=1500, seed=seed)
    df.to_csv(DEFAULT_DATASET_PATH, index=False)
    return df, f"Auto-Generated Sample Dataset ({DEFAULT_DATASET_PATH.name})"


def split_dataset(
    df: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 70% Train / 15% Validation / 15% Test split."""
    df_train, df_temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp["label"], random_state=seed
    )
    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute classification metrics, confusion matrix, and downsampled ROC curve points."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "roc_fpr": [round(float(v), 4) for v in fpr],
        "roc_tpr": [round(float(v), 4) for v in tpr],
    }


def predict_ann(model: ReviewGuardANN, X: np.ndarray) -> np.ndarray:
    """Run inference in eval mode with gradient tracking disabled."""
    model.eval()
    with torch.no_grad():
        tensor_x = torch.tensor(X, dtype=torch.float32)
        probs = model(tensor_x).squeeze(1).cpu().numpy()
    return probs


def train_ann_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    epochs: int = 45,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    use_batchnorm: bool = True,
    use_dropout: bool = True,
    early_stopping: bool = True,
    patience: int = 8,
    min_delta: float = 1e-4,
    seed: int = 42,
) -> Tuple[ReviewGuardANN, Dict[str, Any]]:
    """Train a ReviewGuardANN instance and record per-epoch loss/accuracy history."""
    set_seed(seed)

    model = ReviewGuardANN(
        input_dim=input_dim,
        hidden_dims=(128, 64),
        dropout_rates=(0.35, 0.25),
        use_batchnorm=use_batchnorm,
        use_dropout=use_dropout,
    )

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    history: Dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "best_epoch": epochs,
        "stopped_epoch": epochs,
        "best_val_loss": float("inf"),
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve_count = 0

    for epoch in range(1, epochs + 1):
        # --- Training step ---
        model.train()
        for batch_x, batch_y in train_loader:
            # BatchNorm1d requires >1 sample during training
            if use_batchnorm and batch_x.size(0) < 2:
                continue
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

        # --- Epoch-end evaluation in eval mode ---
        model.eval()
        with torch.no_grad():
            tr_probs = model(X_train_t)
            tr_loss = float(criterion(tr_probs, y_train_t).item())
            tr_acc = float(((tr_probs.squeeze(1).numpy() >= 0.5).astype(int) == y_train).mean())

            va_probs = model(X_val_t)
            va_loss = float(criterion(va_probs, y_val_t).item())
            va_acc = float(((va_probs.squeeze(1).numpy() >= 0.5).astype(int) == y_val).mean())

        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))

        if va_loss < best_val_loss - min_delta:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            history["best_val_loss"] = round(best_val_loss, 5)
            no_improve_count = 0
        else:
            no_improve_count += 1

        if early_stopping and no_improve_count >= patience:
            history["stopped_epoch"] = epoch
            break

    if early_stopping:
        model.load_state_dict(best_state)
    else:
        history["best_val_loss"] = round(min(history["val_loss"]), 5)

    return model, history


def run_training_pipeline(
    csv_path: Optional[Path | str] = None,
    epochs: int = 45,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete training, baseline comparison, ablation study, and artifact saving."""
    set_seed(seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & split without leakage
    df, dataset_source = load_or_create_dataset(csv_path=csv_path, seed=seed)
    df_train, df_val, df_test = split_dataset(df, seed=seed)

    # 2. Fit preprocessing strictly on Training set
    pipeline = FeaturePipeline(max_tfidf_features=250)
    X_train = pipeline.fit_transform(df_train)
    X_val = pipeline.transform(df_val)
    X_test = pipeline.transform(df_test)

    y_train = df_train["label"].values.astype(int)
    y_val = df_val["label"].values.astype(int)
    y_test = df_test["label"].values.astype(int)

    # 3. Baseline Model: Logistic Regression on the exact same split & features
    baseline_clf = LogisticRegression(max_iter=1000, random_state=seed)
    baseline_clf.fit(X_train, y_train)
    baseline_test_probs = baseline_clf.predict_proba(X_test)[:, 1]
    baseline_metrics = evaluate_predictions(y_test, baseline_test_probs)

    # 4. Primary Model: Regularized ANN (BatchNorm + Dropout + Weight Decay + EarlyStopping)
    reg_ann, reg_history = train_ann_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        input_dim=pipeline.input_dim,
        epochs=epochs,
        lr=1e-3,
        weight_decay=1e-4,
        use_batchnorm=True,
        use_dropout=True,
        early_stopping=True,
        patience=8,
        seed=seed,
    )
    reg_test_probs = predict_ann(reg_ann, X_test)
    reg_metrics = evaluate_predictions(y_test, reg_test_probs)
    best_ep_idx = reg_history["best_epoch"] - 1
    reg_metrics["train_val_acc_gap"] = round(
        float(reg_history["train_acc"][best_ep_idx] - reg_history["val_acc"][best_ep_idx]), 4
    )
    reg_metrics["final_val_loss"] = reg_history["val_loss"][best_ep_idx]

    # 5. Ablation Model: Unregularized ANN (No BatchNorm, No Dropout, No Weight Decay, No EarlyStopping)
    unreg_ann, unreg_history = train_ann_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        input_dim=pipeline.input_dim,
        epochs=epochs,
        lr=2e-3,
        weight_decay=0.0,
        use_batchnorm=False,
        use_dropout=False,
        early_stopping=False,
        seed=seed,
    )
    unreg_test_probs = predict_ann(unreg_ann, X_test)
    unreg_metrics = evaluate_predictions(y_test, unreg_test_probs)
    unreg_metrics["train_val_acc_gap"] = round(
        float(unreg_history["train_acc"][-1] - unreg_history["val_acc"][-1]), 4
    )
    unreg_metrics["final_val_loss"] = unreg_history["val_loss"][-1]

    # 6. Persist artifacts for fast Streamlit startup
    checkpoint = {
        "state_dict": reg_ann.state_dict(),
        "input_dim": reg_ann.input_dim,
        "hidden_dims": reg_ann.hidden_dims,
        "dropout_rates": reg_ann.dropout_rates,
        "use_batchnorm": reg_ann.use_batchnorm,
        "use_dropout": reg_ann.use_dropout,
        "param_count": reg_ann.count_parameters(),
    }
    torch.save(checkpoint, MODEL_PATH)
    pipeline.save(PIPELINE_PATH)

    metrics_payload: Dict[str, Any] = {
        "dataset": {
            "source": dataset_source,
            "total_samples": int(len(df)),
            "train_samples": int(len(df_train)),
            "val_samples": int(len(df_val)),
            "test_samples": int(len(df_test)),
            "genuine_count": int((df["label"] == 0).sum()),
            "suspicious_count": int((df["label"] == 1).sum()),
            "input_dim": int(pipeline.input_dim),
            "tfidf_dim": int(pipeline.input_dim - len(BEHAVIORAL_FEATURE_NAMES)),
            "behavioral_dim": int(len(BEHAVIORAL_FEATURE_NAMES)),
            "behavioral_features": BEHAVIORAL_FEATURE_NAMES,
        },
        "architecture": {
            "hidden_dims": reg_ann.hidden_dims,
            "dropout_rates": reg_ann.dropout_rates,
            "param_count": int(reg_ann.count_parameters()),
            "optimizer": "Adam (lr=0.001, weight_decay=1e-4)",
            "loss": "Binary Cross-Entropy (BCELoss)",
            "activation_hidden": "ReLU",
            "activation_output": "Sigmoid",
        },
        "models": {
            "regularized_ann": reg_metrics,
            "unregularized_ann": unreg_metrics,
            "logistic_regression": baseline_metrics,
        },
        "history": {
            "regularized_ann": reg_history,
            "unregularized_ann": unreg_history,
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReviewGuard AI ANN & Baseline models.")
    parser.add_argument("--csv", type=str, default=None, help="Optional path to labeled CSV dataset.")
    parser.add_argument("--epochs", type=int, default=45, help="Max training epochs (default: 45).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    print("=" * 68)
    print("ReviewGuard AI - Training Pipeline (ANN + Baseline + Ablation)")
    print("=" * 68)
    metrics = run_training_pipeline(csv_path=args.csv, epochs=args.epochs, seed=args.seed)

    ds = metrics["dataset"]
    print(f"Dataset Source   : {ds['source']}")
    print(
        f"Split Sizes      : Train={ds['train_samples']} | Val={ds['val_samples']} | Test={ds['test_samples']}"
    )
    print(
        f"Input Features   : {ds['input_dim']} ({ds['tfidf_dim']} TF-IDF + {ds['behavioral_dim']} Behavioral)"
    )
    print(f"ANN Parameters   : {metrics['architecture']['param_count']:,}")
    print("-" * 68)
    print(f"{'Model':<24} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8}")
    print("-" * 68)
    for key, label in [
        ("logistic_regression", "Logistic Regression"),
        ("unregularized_ann", "Unregularized ANN"),
        ("regularized_ann", "Regularized ANN (Ours)"),
    ]:
        m = metrics["models"][key]
        print(
            f"{label:<24} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
            f"{m['recall']:>8.4f} {m['f1_score']:>8.4f} {m['roc_auc']:>8.4f}"
        )
    print("-" * 68)
    reg_h = metrics["history"]["regularized_ann"]
    unreg_h = metrics["history"]["unregularized_ann"]
    print(
        f"Regularized ANN  : Stopped at epoch {reg_h['stopped_epoch']} "
        f"(Best epoch {reg_h['best_epoch']}, Best Val Loss = {reg_h['best_val_loss']:.5f})"
    )
    print(
        f"Unregularized ANN: Ran {len(unreg_h['val_loss'])} epochs "
        f"(Final Val Loss = {unreg_h['val_loss'][-1]:.5f}, Best Val Loss = {unreg_h['best_val_loss']:.5f})"
    )
    print(f"Saved artifacts  : {ARTIFACTS_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
