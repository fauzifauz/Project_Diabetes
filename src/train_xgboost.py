"""XGBoost Training and Threshold Optimization module.
Uses cost-sensitive scale_pos_weight and early stopping on validation data.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_recall_curve
import joblib

from config.config import XGBOOST_CONFIG, MODEL_PATHS


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Calculate scale_pos_weight = negative_count / positive_count from training set."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    return float(neg_count / pos_count)


def find_optimal_threshold(y_true: pd.Series, y_probs: np.ndarray) -> Tuple[float, float]:
    """Determine probability threshold that maximizes F1-Score on validation set.
    
    Args:
        y_true: Ground truth binary labels.
        y_probs: Predicted probabilities for positive class (diabetes=1).
        
    Returns:
        Tuple[float, float]: (best_threshold, best_f1)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]),
        0.0
    )
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    return best_threshold, best_f1


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    custom_params: Dict[str, Any] = None,
    early_stopping_rounds: int = 50
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Train XGBoost model with early stopping on validation set and find optimal threshold.
    
    Returns:
        Tuple[XGBClassifier, Dict[str, Any]]: Trained model and training info dictionary.
    """
    params = XGBOOST_CONFIG.copy()
    if custom_params:
        params.update(custom_params)
        
    scale_pos_weight = compute_scale_pos_weight(y_train)
    params["scale_pos_weight"] = scale_pos_weight
    params["early_stopping_rounds"] = early_stopping_rounds
    
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Threshold optimization on validation data
    val_probs = model.predict_proba(X_val)[:, 1]
    best_threshold, best_val_f1 = find_optimal_threshold(y_val, val_probs)
    
    best_iteration = model.best_iteration if hasattr(model, "best_iteration") else params.get("n_estimators")
    
    info = {
        "algorithm": "XGBoost",
        "scale_pos_weight": round(scale_pos_weight, 4),
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
        "optimal_threshold": round(best_threshold, 4),
        "val_f1_at_optimal_threshold": round(best_val_f1, 4),
        "hyperparameters": params
    }
    
    return model, info


def save_xgboost_artifacts(model: xgb.XGBClassifier, filepath: str = None) -> None:
    """Serialize XGBoost model to native .json format and joblib format."""
    json_path = MODEL_PATHS["xgboost_model"]
    model.save_model(str(json_path))
    joblib.dump(model, str(json_path).replace(".json", ".pkl"))
